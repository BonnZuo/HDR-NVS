"""Single-exposure COLMAP (binary/text) and NeRF/Blender scene loaders."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import fnmatch
import json
import math
import struct

import numpy as np
from PIL import Image
import torch

from .camera import Camera
from .math_utils import quaternion_to_matrix


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4)


def linear_to_srgb(x):
    x = x.clamp_min(0)
    return torch.where(x <= 0.0031308, 12.92*x, 1.055*x.pow(1/2.4)-0.055)


def align_hdr_scale(hdr, reference, ldr):
    """Fit one scalar on pixels whose LDR RGB channels all lie in [0.05,.85]."""
    valid = ((ldr >= .05) & (ldr <= .85)).all(dim=1, keepdim=True).expand_as(hdr)
    scale = (reference[valid]/hdr[valid].clamp_min(1e-6)).median() if valid.any() else hdr.new_tensor(1.)
    return hdr*scale, scale


class RecurrentHDRPriors:
    """Train-only stage cache. Held-out observations are rejected before any IO."""
    def __init__(self, directory, scene, steps=3, max_step_ev=2.,
                 prior_target_mode='native_steps', progressive_caps=(1.5, 3.0)):
        self.directory = Path(directory)
        self.scene, self.steps, self.max_step_ev = scene, steps, max_step_ev
        self.prior_target_mode, self.progressive_caps = prior_target_mode, tuple(progressive_caps)
        if prior_target_mode not in ('native_steps', 'final_progressive', 'ev1_progressive'):
            raise ValueError('Unknown prior target mode')
        if prior_target_mode == 'final_progressive':
            if (len(self.progressive_caps) != steps-1 or
                    not all(math.isfinite(c) and c > 0 for c in self.progressive_caps) or
                    any(a >= b for a, b in zip(self.progressive_caps, self.progressive_caps[1:]))):
                raise ValueError('Progressive caps must be positive, increasing, and match steps-1')
        self.allowed = {str(v.image_path.resolve()) for v in scene.train}
        if self.allowed & {str(v.image_path.resolve()) for v in scene.test}:
            raise ValueError('Training and held-out views overlap')

    @lru_cache(maxsize=32)
    def _load(self, path, width, height):
        if str(Path(path).resolve()) not in self.allowed:
            raise ValueError('Held-out view cannot access training priors')
        directory = self.directory/Path(path).stem
        if self.prior_target_mode in ('final_progressive', 'ev1_progressive'):
            path_final = directory/f'step_{self.steps}.npy'
            if not path_final.exists():
                path_final = directory/'final.npy'
            final = self._array(path_final, width, height)
            ldr = self.scene.image(path, width, height)
            # Align once before applying caps in the LDR exposure scale. Separate
            # per-stage scaling can undo caps and break monotonic ordering.
            final, scale = align_hdr_scale(final, ldr, ldr)
            caps = ([2.**k for k in range(1, self.steps+1)]
                    if self.prior_target_mode == 'ev1_progressive' else None)
            targets = ([final.clamp(0, cap) for cap in caps] if caps is not None else
                       [final.clamp(0, cap) for cap in self.progressive_caps]+[final])
            return targets, [float(scale)]*self.steps
        paths = [directory/f'step_{t}.npy' for t in range(1, self.steps+1)]
        fallback = not any(p.exists() for p in paths)
        if fallback:
            final = self._array(directory/'final.npy', width, height)
            targets = [final.clamp(0, 2**(t*self.max_step_ev)) for t in range(1, self.steps+1)]
        else:
            targets = [self._array(p, width, height) for p in paths]
        ldr = self.scene.image(path, width, height)
        aligned = [align_hdr_scale(t, ldr, ldr) for t in targets]
        return [t for t, _ in aligned], [float(s) for _, s in aligned]

    @staticmethod
    def _array(path, width, height):
        array = np.load(path, allow_pickle=False)
        if array.ndim != 3 or array.shape[-1] != 3 or not np.isfinite(array).all() or (array < 0).any():
            raise ValueError(f'Invalid linear RGB HDR prior: {path}')
        tensor = torch.from_numpy(array.astype(np.float32)).permute(2, 0, 1)[None]
        if tensor.shape[-2:] != (height, width):
            tensor = torch.nn.functional.interpolate(tensor, (height, width), mode='area')
        return tensor

    def get(self, observation, device='cuda'):
        c = observation.camera
        targets, _ = self._load(str(observation.image_path), c.width, c.height)
        return [t.to(device) for t in targets]


@dataclass
class Observation:
    camera: Camera
    image_path: Path


def _unpack(f, fmt):
    fmt = "<"+fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def _records(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def _read_colmap(root):
    sparse = root/"sparse"/"0"
    if not sparse.exists():
        sparse = root/"sparse"
    cameras, poses, points, colors = {}, [], [], []
    if (sparse/"cameras.bin").exists():
        # Distorted camera models are parsed to give a useful undistortion error.
        param_counts = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
        with open(sparse/"cameras.bin", "rb") as f:
            for _ in range(_unpack(f, "Q")[0]):
                cid, model, w, h = _unpack(f, "iiQQ")
                if model not in param_counts:
                    raise ValueError(f"Unsupported COLMAP camera model ID {model}; undistort first")
                params = _unpack(f, "d"*param_counts[model])
                cameras[cid] = (model, w, h, params)
        with open(sparse/"images.bin", "rb") as f:
            for _ in range(_unpack(f, "Q")[0]):
                values = _unpack(f, "i7di")
                name = bytearray()
                while True:
                    char = f.read(1)
                    if char == b"\0":
                        break
                    if not char:
                        raise ValueError("Truncated COLMAP image name")
                    name.extend(char)
                poses.append((values[-1], values[1:5], values[5:8], name.decode("utf-8")))
                f.seek(24*_unpack(f, "Q")[0], 1)
        with open(sparse/"points3D.bin", "rb") as f:
            for _ in range(_unpack(f, "Q")[0]):
                values = _unpack(f, "Q3d3Bd")
                points.append(values[1:4])
                colors.append(values[4:7])
                f.seek(8*_unpack(f, "Q")[0], 1)
    else:
        for line in _records(sparse/"cameras.txt"):
            cid, model, w, h, *params = line.split()
            cameras[int(cid)] = (model, int(w), int(h), list(map(float, params)))
        # images.txt has two lines per image; observation lines may be empty.
        with open(sparse/"images.txt") as f:
            while True:
                line = f.readline()
                if not line:
                    break
                if not line.strip() or line.startswith("#"):
                    continue
                values = line.strip().split(maxsplit=9)
                poses.append((int(values[8]), list(map(float, values[1:5])),
                              list(map(float, values[5:8])), values[9]))
                f.readline()
        for line in _records(sparse/"points3D.txt"):
            values = line.split()
            points.append(list(map(float, values[1:4])))
            colors.append(list(map(int, values[4:7])))
    views = []
    for cid, q, t, name in sorted(poses, key=lambda p: p[-1]):
        model, w, h, params = cameras[cid]
        if model in (0, "SIMPLE_PINHOLE"):
            fx = fy = params[0]
            cx, cy = params[1:3]
        elif model in (1, "PINHOLE"):
            fx, fy, cx, cy = params[:4]
        else:
            raise ValueError(f"Camera {model} is distorted. Use COLMAP image_undistorter first.")
        transform = torch.eye(4)
        transform[:3, :3] = quaternion_to_matrix(torch.tensor(q, dtype=torch.float32))
        transform[:3, 3] = torch.tensor(t)
        k = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
        views.append(Observation(Camera(transform, k, w, h, name), root/"images"/name))
    return views, np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.float32)/255


def _read_blender(root, split):
    path = root/f"transforms_{split}.json"
    if not path.exists() and split == "train":
        path = root/"transforms.json"
    meta = json.loads(path.read_text())
    views = []
    for frame in meta["frames"]:
        path = root/frame["file_path"]
        if not path.suffix:
            path = path.with_suffix(".png")
        with Image.open(path) as image:
            w, h = image.size
        fx = float(frame.get("fl_x", meta.get("fl_x", 0)))
        if not fx:
            fx = w/(2*math.tan(meta["camera_angle_x"]/2))
        fy = float(frame.get("fl_y", meta.get("fl_y", fx)))
        cx, cy = frame.get("cx", meta.get("cx", w/2)), frame.get("cy", meta.get("cy", h/2))
        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV
        k = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
        views.append(Observation(Camera(torch.linalg.inv(c2w), k, w, h, path.name), path))
    return views


class SceneDataset:
    def __init__(self, root, max_dimension=800, image_glob="*", color_space="srgb",
                 white_background=False, eval_every=8, seed=0, initial_points=10000):
        self.root = Path(root).resolve()
        self.color_space = color_space
        self.white_background = white_background
        if color_space not in ("linear", "srgb") or max_dimension < 1 or eval_every < 0:
            raise ValueError("Invalid data configuration")
        if (self.root/"sparse").exists():
            views, points, colors = _read_colmap(self.root)
            views = [v for v in views if fnmatch.fnmatch(v.camera.name, image_glob)]
            self.test = [v for i, v in enumerate(views) if eval_every and i % eval_every == 0]
            self.train = [v for i, v in enumerate(views) if not eval_every or i % eval_every != 0]
        else:
            self.train = [v for v in _read_blender(self.root, "train") if fnmatch.fnmatch(v.camera.name, image_glob)]
            self.test = (_read_blender(self.root, "test") if (self.root/"transforms_test.json").exists() else [])
            if not self.train:
                raise ValueError("No training views selected; check image_glob")
            rng = np.random.default_rng(seed)
            # Blender scenes have no SfM cloud; standard random initialization in scene bounds.
            centers = torch.stack([v.camera.center for v in self.train]).numpy()
            center = centers.mean(0)
            radius = max(float(np.linalg.norm(centers-center, axis=1).max())*0.5, 0.1)
            points = rng.uniform(-radius, radius, size=(initial_points, 3)).astype(np.float32)+center
            colors = np.full_like(points, 0.5)
        if not self.train:
            raise ValueError("No training views selected; check image_glob and eval_every")
        if not len(points):
            raise ValueError("No initial point cloud; run SfM or use a Blender scene")
        # Scale intrinsics to actual image dimensions, then to the requested resolution.
        for view in self.train+self.test:
            with Image.open(view.image_path) as image:
                original_w, original_h = image.size
            scale = min(1.0, max_dimension/max(original_w, original_h))
            w, h = max(1, round(original_w*scale)), max(1, round(original_h*scale))
            view.camera.intrinsics[0] *= w/view.camera.width
            view.camera.intrinsics[1] *= h/view.camera.height
            view.camera.width, view.camera.height = w, h
        self.points = torch.as_tensor(points)
        self.colors = torch.as_tensor(colors)
        if color_space == "srgb":
            self.colors = srgb_to_linear(self.colors)
        centers = torch.stack([v.camera.center for v in self.train])
        self.extent = max(float((centers-centers.mean(0)).norm(dim=-1).max())*1.1, 0.1)

    @lru_cache(maxsize=32)
    def image(self, path, width, height):
        with Image.open(path) as source:
            image = source.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
            rgba = torch.tensor(np.asarray(image).copy(), dtype=torch.float32).permute(2, 0, 1)/255
        rgb, alpha = rgba[:3], rgba[3:4]
        if self.color_space == "srgb":
            rgb = srgb_to_linear(rgb)
        # Alpha compositing takes place in linear space.
        return (rgb*alpha+(1.0 if self.white_background else 0.0)*(1-alpha))[None]

    def target(self, observation, device="cuda"):
        c = observation.camera
        return self.image(str(observation.image_path), c.width, c.height).to(device)


def load_camera_path(path):
    """JSON list of OpenCV cameras for explicit novel-view rendering."""
    cameras = []
    for i, item in enumerate(json.loads(Path(path).read_text())):
        camera = Camera(torch.tensor(item["world_to_camera"], dtype=torch.float32),
                        torch.tensor(item["intrinsics"], dtype=torch.float32),
                        int(item["width"]), int(item["height"]), item.get("name", f"novel_{i:04d}"))
        if camera.world_to_camera.shape != (4, 4) or camera.intrinsics.shape != (3, 3):
            raise ValueError("Camera matrices must have shapes [4,4] and [3,3]")
        if min(camera.width, camera.height) < 1:
            raise ValueError("Camera resolution must be positive")
        cameras.append(camera)
    return cameras
