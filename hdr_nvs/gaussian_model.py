from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .math_utils import C0, quaternion_to_matrix


@dataclass
class OptimizationConfig:
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    feature_lr: float = 0.0025
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    latent_lr_init: float = 0.01
    latent_lr_final: float = 0.001
    max_steps: int = 30000
    percent_dense: float = 0.01


class GaussianModel(nn.Module):
    """3DGS attributes with topology-aware latent and Adam state management."""
    fields = {"xyz": "_xyz", "f_dc": "_features_dc", "f_rest": "_features_rest",
              "opacity": "_opacity", "scaling": "_scaling", "rotation": "_rotation",
              "specular_latents": "_specular_latents"}

    def __init__(self, sh_degree=3, latent_dim=16, device="cuda", color_mode="sh_residual"):
        super().__init__()
        if not 0 <= sh_degree <= 3 or latent_dim < 0:
            raise ValueError("Require SH degree 0..3 and nonnegative latent_dim")
        if color_mode not in ("sh_residual", "sh0_residual", "full_latent", "dual_sh_gain"):
            raise ValueError(f"Unknown color mode: {color_mode}")
        if color_mode == "full_latent" and latent_dim == 0:
            raise ValueError("full_latent requires positive latent_dim")
        self.color_mode = color_mode
        if color_mode in ("sh0_residual", "full_latent"):
            sh_degree = 0
        # Full latent has no SH parameters or optimizer/topology entries.
        self.fields = {k: v for k, v in type(self).fields.items()
                       if color_mode != "full_latent" or k not in ("f_dc", "f_rest")}
        if color_mode == "dual_sh_gain":
            self.fields.update(gain_dc="_gain_dc", gain_rest="_gain_rest")
        self.max_sh_degree, self.active_sh_degree = sh_degree, 0
        self.latent_dim = latent_dim
        shapes = [(0, 3), (0, 1, 3), (0, (sh_degree+1)**2-1, 3), (0, 1),
                  (0, 3), (0, 4), (0, latent_dim)]
        for (name, attr), shape in zip(type(self).fields.items(), shapes):
            if name in self.fields:
                setattr(self, attr, nn.Parameter(torch.empty(shape, device=device)))
        if color_mode == "dual_sh_gain":
            self._gain_dc = nn.Parameter(torch.empty(0, 1, 3, device=device))
            self._gain_rest = nn.Parameter(torch.empty(0, (sh_degree+1)**2-1, 3, device=device))
        for name in ("max_radii2D", "xyz_gradient_accum", "denom"):
            self.register_buffer(name, torch.zeros(0, device=device))
        self.optimizer = None
        self.spatial_lr_scale = 1.0
        self.optimization_config = OptimizationConfig()

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_scaling(self):
        return self._scaling.exp()

    @property
    def get_rotation(self):
        return F.normalize(self._rotation, dim=-1)

    @property
    def get_opacity(self):
        return self._opacity.sigmoid()

    @property
    def get_specular_latents(self):
        return self._specular_latents

    def _reset_stats(self):
        n = len(self._xyz)
        for name in ("max_radii2D", "xyz_gradient_accum", "denom"):
            setattr(self, name, self._xyz.new_zeros(n))

    @torch.no_grad()
    def create_from_pcd(self, points, colors=None, spatial_lr_scale=1.0):
        """Accept arrays, tensors, or a BasicPointCloud-like object."""
        if colors is None:
            points, colors = points.points, points.colors
        points = torch.as_tensor(points, dtype=torch.float32, device=self._xyz.device)
        colors = torch.as_tensor(colors, dtype=torch.float32, device=points.device)
        if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape or not len(points):
            raise ValueError("Expected nonempty points and RGB colors with shape [N,3]")
        if not torch.isfinite(points).all() or not torch.isfinite(colors).all():
            raise ValueError("Point cloud contains non-finite values")
        if colors.min() < 0 or colors.max() > 1:
            raise ValueError("Point colors must be in [0,1]")
        # KD-tree avoids the quadratic memory of torch.cdist for large SfM clouds.
        from scipy.spatial import cKDTree
        if len(points) > 1:
            distances = cKDTree(points.cpu().numpy()).query(points.cpu().numpy(), k=2)[0][:, 1]
            scale = torch.as_tensor(distances, device=points.device, dtype=points.dtype).clamp_min(1e-4)
        else:
            scale = points.new_full((1,), 0.01)
        n = len(points)
        self._xyz = nn.Parameter(points.clone())
        if self.color_mode != "full_latent":
            self._features_dc = nn.Parameter(((colors-0.5)/C0)[:, None].clone())
            self._features_rest = nn.Parameter(points.new_zeros(n, (self.max_sh_degree+1)**2-1, 3))
        if self.color_mode == "dual_sh_gain":
            self._gain_dc = nn.Parameter(points.new_zeros(n, 1, 3))
            self._gain_rest = nn.Parameter(points.new_zeros(n, (self.max_sh_degree+1)**2-1, 3))
        self._scaling = nn.Parameter(scale.log()[:, None].repeat(1, 3))
        rotations = points.new_zeros(n, 4)
        rotations[:, 0] = 1
        self._rotation = nn.Parameter(rotations)
        self._opacity = nn.Parameter(points.new_full((n, 1), torch.logit(torch.tensor(0.1)).item()))
        self._specular_latents = nn.Parameter(points.new_zeros(n, self.latent_dim))
        self.spatial_lr_scale = float(spatial_lr_scale)
        self.optimizer = None
        self._reset_stats()

    def oneupSHdegree(self):
        self.active_sh_degree = min(self.active_sh_degree+1, self.max_sh_degree)

    def training_setup(self, config=None):
        self.optimization_config = config or OptimizationConfig()
        c = self.optimization_config
        rates = dict(zip(type(self).fields, [c.position_lr_init*self.spatial_lr_scale,
                     c.feature_lr, c.feature_lr/20, c.opacity_lr, c.scaling_lr,
                     c.rotation_lr, c.latent_lr_init]))
        rates.update(gain_dc=c.feature_lr, gain_rest=c.feature_lr/20)
        self.optimizer = torch.optim.Adam([
            {"params": [getattr(self, attr)], "lr": rates[name], "name": name}
            for name, attr in self.fields.items()
        ], lr=0, eps=1e-15)
        self._reset_stats()

    def update_learning_rate(self, step):
        c = self.optimization_config
        t = min(max(step / max(c.max_steps, 1), 0.0), 1.0)
        for group in self.optimizer.param_groups:
            if group["name"] in ("xyz", "specular_latents"):
                init, final = ((c.position_lr_init, c.position_lr_final) if group["name"] == "xyz"
                               else (c.latent_lr_init, c.latent_lr_final))
                scale = self.spatial_lr_scale if group["name"] == "xyz" else 1
                group["lr"] = init * (final/init)**t * scale

    @torch.no_grad()
    def _remap(self, indices, fresh=None, overrides=None):
        """Remap EVERY point attribute and Adam moment using the same index map.

        Fresh children inherit parameter values but start with zero Adam moments.
        Works before the first optimizer step, when Adam state does not yet exist.
        """
        overrides = overrides or {}
        for name, attr in self.fields.items():
            old = getattr(self, attr)
            new = nn.Parameter(overrides.get(name, old[indices]).detach().clone())
            if self.optimizer is not None:
                group = next(g for g in self.optimizer.param_groups if g["name"] == name)
                state = self.optimizer.state.pop(old, None)
                group["params"][0] = new
                if state is not None:
                    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if key in state:
                            state[key] = state[key][indices].clone()
                            if fresh is not None:
                                state[key][fresh] = 0
                    self.optimizer.state[new] = state
            setattr(self, attr, new)
        for name in ("max_radii2D", "xyz_gradient_accum", "denom"):
            values = getattr(self, name)[indices].clone()
            if fresh is not None:
                values[fresh] = 0
            setattr(self, name, values)

    @torch.no_grad()
    def prune_points(self, remove):
        if remove.shape != (len(self._xyz),) or remove.dtype != torch.bool:
            raise ValueError("Pruning mask must be bool [N]")
        if remove.all():
            remove = remove.clone()
            remove[self.get_opacity[:, 0].argmax()] = False
        self._remap((~remove).nonzero(as_tuple=True)[0])

    @torch.no_grad()
    def densify_and_clone(self, grads, grad_threshold, scene_extent, max_points=None):
        score = grads.norm(dim=-1) if grads.ndim > 1 else grads.abs()
        selected = ((score >= grad_threshold) &
                    (self.get_scaling.max(-1).values <= self.optimization_config.percent_dense*scene_extent))
        children = selected.nonzero(as_tuple=True)[0]
        if max_points is not None:
            children = children[:max(0, max_points-len(self._xyz))]
        if not len(children):
            return
        n = len(self._xyz)
        indices = torch.cat((torch.arange(n, device=self._xyz.device), children))
        self._remap(indices, torch.arange(len(indices), device=indices.device) >= n)

    @torch.no_grad()
    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, max_points=None):
        if N < 2:
            raise ValueError("Split requires at least two children")
        score = self._xyz.new_zeros(len(self._xyz))
        score[:len(grads)] = grads.reshape(len(grads), -1).norm(dim=-1)
        selected = ((score >= grad_threshold) &
                    (self.get_scaling.max(-1).values > self.optimization_config.percent_dense*scene_extent))
        parents = selected.nonzero(as_tuple=True)[0]
        if max_points is not None:
            parents = parents[:max(0, (max_points-len(self._xyz))//(N-1))]
        if not len(parents):
            return
        selected.zero_()
        selected[parents] = True
        kept = (~selected).nonzero(as_tuple=True)[0]
        children = parents.repeat_interleave(N)
        indices = torch.cat((kept, children))
        xyz = self._xyz[indices].clone()
        scales = self._scaling[indices].clone()
        offsets = torch.randn_like(xyz[len(kept):]) * self.get_scaling[children]
        xyz[len(kept):] += torch.einsum("nij,nj->ni", quaternion_to_matrix(self._rotation[children]), offsets)
        scales[len(kept):] -= np.log(0.8*N)
        fresh = torch.arange(len(indices), device=indices.device) >= len(kept)
        self._remap(indices, fresh, {"xyz": xyz, "scaling": scales})

    @torch.no_grad()
    def add_densification_stats(self, means2d, visible, width, height):
        if means2d.grad is None:
            return
        grad = means2d.grad[0].clone()
        grad *= grad.new_tensor([width/2, height/2])  # pixels -> 3DGS normalized-screen gradient
        self.xyz_gradient_accum[visible] += grad[visible].norm(dim=-1)
        self.denom[visible] += 1

    @torch.no_grad()
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size=None, max_points=None):
        grads = (self.xyz_gradient_accum/self.denom.clamp_min(1)).nan_to_num()
        self.densify_and_clone(grads, max_grad, extent, max_points)
        self.densify_and_split(grads, max_grad, extent, max_points=max_points)
        remove = self.get_opacity[:, 0] < min_opacity
        if max_screen_size is not None:
            remove |= self.max_radii2D > max_screen_size
        self.prune_points(remove)
        self._reset_stats()

    @torch.no_grad()
    def reset_opacity(self):
        self._opacity.copy_(torch.logit(self.get_opacity.clamp_max(0.01)))
        if self.optimizer is not None:
            state = self.optimizer.state.get(self._opacity, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key].zero_()

    def capture(self):
        return {"color_mode": self.color_mode, "sh_degree": self.max_sh_degree, "active_sh_degree": self.active_sh_degree,
                "latent_dim": self.latent_dim, "spatial_lr_scale": self.spatial_lr_scale,
                "state_dict": self.state_dict(), "optimization_config": asdict(self.optimization_config),
                "optimizer": self.optimizer.state_dict() if self.optimizer else None}

    def restore(self, saved, training=True):
        if (saved.get("color_mode", "sh_residual") != self.color_mode or
                saved["sh_degree"] != self.max_sh_degree or saved["latent_dim"] != self.latent_dim):
            raise ValueError("Checkpoint model dimensions do not match")
        device = self._xyz.device
        for attr in self.fields.values():
            setattr(self, attr, nn.Parameter(saved["state_dict"][attr].to(device).clone()))
        self.active_sh_degree = saved["active_sh_degree"]
        self.spatial_lr_scale = saved["spatial_lr_scale"]
        self.optimizer = None
        if training:
            self.training_setup(OptimizationConfig(**saved["optimization_config"]))
        self._reset_stats()
        self.load_state_dict(saved["state_dict"])
        if training and saved["optimizer"] is not None:
            self.optimizer.load_state_dict(saved["optimizer"])

    def save_ply(self, path):
        """3DGS-compatible properties plus specular_latent_0..C-1."""
        from plyfile import PlyData, PlyElement
        xyz = self._xyz.detach().cpu().numpy()
        columns = {k: xyz[:, i] for i, k in enumerate(("x", "y", "z"))}
        columns.update({k: np.zeros(len(xyz)) for k in ("nx", "ny", "nz")})
        attributes = [("scale", self._scaling), ("rot", self._rotation),
                      ("specular_latent", self._specular_latents)]
        if self.color_mode != "full_latent":
            attributes = [("f_dc", self._features_dc.transpose(1, 2).flatten(1)),
                          ("f_rest", self._features_rest.transpose(1, 2).flatten(1))] + attributes
        if self.color_mode == "dual_sh_gain":
            attributes += [("gain_dc", self._gain_dc.transpose(1, 2).flatten(1)),
                           ("gain_rest", self._gain_rest.transpose(1, 2).flatten(1))]
        for prefix, attr in attributes:
            for j in range(attr.shape[1]):
                columns[f"{prefix}_{j}"] = attr[:, j].detach().cpu().numpy()
        columns["opacity"] = self._opacity[:, 0].detach().cpu().numpy()
        vertices = np.empty(len(xyz), dtype=[(k, "f4") for k in columns])
        for k, v in columns.items():
            vertices[k] = v
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))

    def load_ply(self, path):
        from plyfile import PlyData
        v = PlyData.read(str(path))["vertex"]
        device = self._xyz.device
        def read(names):
            return torch.tensor(np.stack([v[n] for n in names], -1), device=device)
        self._xyz = nn.Parameter(read(["x", "y", "z"]))
        n = len(self._xyz)
        if self.color_mode != "full_latent":
            self._features_dc = nn.Parameter(read([f"f_dc_{i}" for i in range(3)]).reshape(n, 3, 1).transpose(1, 2).contiguous())
            count = 3*((self.max_sh_degree+1)**2-1)
            rest = read([f"f_rest_{i}" for i in range(count)]) if count else self._xyz.new_empty(n, 0)
            self._features_rest = nn.Parameter(rest.reshape(n, 3, -1).transpose(1, 2).contiguous())
        if self.color_mode == "dual_sh_gain":
            for prefix, count in (("gain_dc", 1), ("gain_rest", (self.max_sh_degree+1)**2-1)):
                values = read([f"{prefix}_{i}" for i in range(3*count)]) if count else self._xyz.new_empty(n, 0)
                setattr(self, "_"+prefix, nn.Parameter(values.reshape(n, 3, count).transpose(1, 2).contiguous()))
        self._scaling = nn.Parameter(read([f"scale_{i}" for i in range(3)]))
        self._rotation = nn.Parameter(read([f"rot_{i}" for i in range(4)]))
        self._opacity = nn.Parameter(read(["opacity"]))
        names = [f"specular_latent_{i}" for i in range(self.latent_dim)]
        present = [name for name in v.data.dtype.names if name.startswith("specular_latent_")]
        if present and set(present) != set(names):
            raise ValueError("PLY latent dimensions do not match the model")
        self._specular_latents = nn.Parameter(read(names) if present else self._xyz.new_zeros(n, self.latent_dim))
        self.active_sh_degree = self.max_sh_degree
        self.optimizer = None
        self._reset_stats()
