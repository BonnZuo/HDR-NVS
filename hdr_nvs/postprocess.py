"""RecurrentHDR post-processing for a rasterized linear LDR frame."""
from pathlib import Path
import os
import sys
import numpy as np
import torch

from .data import align_hdr_scale


class RecurrentHDRPostprocessor:
    def __init__(self, generator, infer, steps=3, inference_size=512):
        self.generator, self.infer = generator, infer
        self.steps, self.inference_size = steps, inference_size

    @classmethod
    def load(cls, root='/home/intern/RecurrentHDR', weights=None, steps=3, inference_size=512):
        root = Path(root)
        weights = Path(weights) if weights else root/'reproduction/checkpoints/model_weights.pth'
        # RecurrentHDR's image loader imports rawpy even for RGB input. Its
        # original environment supplies that dependency without replacing torch.
        os.environ.setdefault('RHDR_SKIP_BACKBONE_PRETRAINING', '1')
        sys.path.insert(0, str(root))
        site = root/'.venv/lib/python3.10/site-packages'
        if site.is_dir():
            sys.path.append(str(site))
        from src.model.midas_net_full import MidasNet
        from inference import recurrent_inference
        generator = MidasNet(in_c=6, out_c=3, last_residual=True)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        generator.load_state_dict({k[len('generator.'):]: v for k, v in state.items() if k.startswith('generator.')}, strict=True)
        return cls(generator.cuda().eval().requires_grad_(False), recurrent_inference, steps, inference_size)

    @torch.no_grad()
    def __call__(self, ldr):
        if ldr.ndim != 4 or ldr.shape[:2] != (1, 3):
            raise ValueError('Expected one NCHW RGB frame')
        ldr = ldr.clamp(0, 1)
        array = ldr[0].permute(1, 2, 0).cpu().numpy().copy()
        if float(array.max()) <= 1e-8:
            return ldr.clone()
        result = self.infer(self.generator, array, steps=self.steps,
                            inference_size=self.inference_size, force_steps=True)['hdr']
        result = np.asarray(result, dtype=np.float32)
        if result.shape != array.shape or not np.isfinite(result).all() or (result < 0).any():
            raise ValueError('Invalid RecurrentHDR output')
        hdr = torch.from_numpy(result).to(ldr.device).permute(2, 0, 1)[None]
        return align_hdr_scale(hdr, ldr, ldr)[0]
