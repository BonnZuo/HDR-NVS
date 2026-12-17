"""Pseudo-HDR supervision and visibility-gated cross-view base-color guidance."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F

from .math_utils import eval_sh
from .renderer import render


class PseudoHDR:
    def __init__(self, directory, scene, config):
        self.root = Path(directory).resolve()
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        for key in ('source', 'image_glob', 'eval_every', 'color_space'):
            if self.manifest[key] != config[key]:
                raise ValueError(f'Pseudo-HDR manifest {key} does not match training configuration')
        self.views = self.manifest['views']
        missing = [v.camera.name for v in scene.train if v.camera.name not in self.views]
        if missing:
            raise ValueError(f'Pseudo-HDR missing training views: {missing[:5]}')
        self.cache = {}

    def get(self, observation, device):
        name = observation.camera.name
        if name not in self.cache:
            path = self.root/self.views[name]['file']
            arr = np.load(path, allow_pickle=False)
            if arr.ndim != 3 or arr.shape[-1] != 3 or not np.isfinite(arr).all() or arr.min() < 0:
                raise ValueError(f'Invalid pseudo HDR: {path}')
            tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float()
            c = observation.camera
            if tensor.shape[-2:] != (c.height, c.width):
                tensor = F.interpolate(tensor, (c.height,c.width), mode='area')
            self.cache[name] = tensor
        return self.cache[name].to(device)


def pseudo_losses(prediction, target, pseudo, threshold, perceptual=None):
    """Supervise residual against max(pseudo - detached base, 0), only at saturated pixels."""
    mask = (target.amax(1, keepdim=True) > threshold).to(target.dtype)
    residual_target = (pseudo-prediction['base'].detach()).clamp_min(0)
    diff = (torch.log1p(prediction['specular'])-torch.log1p(residual_target)).abs()*mask
    l1 = diff.sum()/(mask.sum()*3).clamp_min(1)
    lp = l1.new_zeros(())
    if perceptual is not None and mask.any():
        # Compose on the same fixed target outside the mask, so only highlights
        # receive LPIPS gradients; use fixed Reinhard to fit LPIPS input range.
        pred_hdr = prediction['base'].detach()+prediction['specular']
        p = pred_hdr/(1+pred_hdr)
        t = pseudo/(1+pseudo)
        p = p*mask+t*(1-mask)
        # Perceptual features at a fixed manageable resolution.
        size = (min(256, p.shape[-2]), min(256, p.shape[-1]))
        if min(size) < 32:
            size = (32, 32)
        p = F.interpolate(p, size, mode='bilinear', align_corners=False)
        t = F.interpolate(t, size, mode='bilinear', align_corners=False)
        lp = perceptual(p*2-1, t*2-1).mean()
    return l1, lp


def _sample(image, xy, width, height):
    grid = torch.stack((2*xy[:,0]/width-1, 2*xy[:,1]/height-1), dim=-1).reshape(1,-1,1,2)
    return F.grid_sample(image, grid, align_corners=False, mode='bilinear', padding_mode='zeros')[0,:,:,0].T


def cross_view_loss(model, decoder, camera_a, target_a, prediction_a, camera_b, target_b,
                    background, threshold, max_samples=4096, generator=None):
    """Use B's unsaturated color to constrain A's base on shared visible surfaces.

    A conservative expected-depth/alpha test rejects projected points behind the
    visible surface. This is a view-invariant base prior, not a claim that true
    specular reflection is view-invariant.
    """
    camera_a, camera_b = camera_a.to(model.get_xyz.device), camera_b.to(model.get_xyz.device)
    with torch.no_grad():
        pb = render(camera_b, model, decoder, background, enable_specular=False, with_depth=True)
        ia, ib = prediction_a['info'], pb['info']
        n = len(model.get_xyz)
        idx = torch.randperm(n, device=model.get_xyz.device, generator=generator)[:max_samples]
        xy_a, xy_b = ia['means2d'][0,idx].detach(), ib['means2d'][0,idx].detach()
        za, zb = ia['depths'][0,idx].detach(), ib['depths'][0,idx].detach()
        valid = torch.ones(len(idx), dtype=torch.bool, device=idx.device)
        for xy, cam, depth, pred in ((xy_a,camera_a,za,prediction_a),(xy_b,camera_b,zb,pb)):
            valid &= (xy[:,0]>=0)&(xy[:,0]<cam.width)&(xy[:,1]>=0)&(xy[:,1]<cam.height)&(depth>0)
            surface = _sample(pred['depth'].detach(), xy, cam.width, cam.height)[:,0]
            alpha = _sample(pred['alpha'].detach(), xy, cam.width, cam.height)[:,0]
            tolerance = torch.maximum(depth.abs()*0.05, model.get_scaling[idx].max(-1).values.detach()*2)
            valid &= (alpha>0.25)&((surface-depth).abs()<tolerance)
        ca = _sample(target_a, xy_a, camera_a.width, camera_a.height)
        cb = _sample(target_b, xy_b, camera_b.width, camera_b.height)
        valid &= (ca.amax(-1)>threshold)&(cb.amax(-1)<threshold*0.9)
    if not valid.any():
        return model.get_xyz.sum()*0, 0
    chosen = idx[valid]
    rays_a = F.normalize(model.get_xyz[chosen]-camera_a.center, dim=-1)
    base_a = (eval_sh(model.active_sh_degree, model.get_features[chosen], rays_a)+0.5).clamp(0,1)
    return (base_a-cb[valid]).abs().mean(), int(valid.sum())
