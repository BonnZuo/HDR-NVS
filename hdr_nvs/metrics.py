"""Scale-aligned held-out HDR protocol; GT-only P99 and log-domain peak."""
import os
from pathlib import Path
import re

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .data import align_hdr_scale
from .losses import ssim


def load_hdr_reference(directory, name, size, device):
    stem = Path(name).stem
    candidates = [Path(directory)/(stem+'.exr'), Path(directory)/(re.sub(r'_\d+$', '', stem)+'.exr')]
    path = next((p for p in candidates if p.is_file()), candidates[0])
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(f'Cannot read HDR reference {path}')
    array = np.ascontiguousarray(array[..., :3][..., ::-1], dtype=np.float32)
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f'Invalid HDR reference {path}')
    value = torch.from_numpy(array).permute(2, 0, 1)[None].to(device)
    if value.shape[-2:] != size:
        value = F.interpolate(value, size, mode='area')
    return value


def psnr(prediction, target, peak=1., mask=None):
    error = (prediction-target).square()
    if mask is not None:
        mask = mask.expand_as(error)
        if not mask.any():
            return None
        error = error[mask]
    mse = error.mean().clamp_min(1e-12)
    return float(10*torch.log10(torch.as_tensor(peak, device=mse.device).square()/mse))


def hdr_metrics(prediction, reference, ldr, saturation_threshold=.890005, mu=5000.):
    if not torch.isfinite(prediction).all():
        raise ValueError('Nonfinite HDR prediction')
    aligned, scale = align_hdr_scale(prediction, reference, ldr)
    peak = torch.quantile(reference.flatten(), .99).clamp_min(1e-6)
    def tone(x):
        return torch.log1p(mu*(x/peak).clamp(0, 1))/np.log1p(mu)
    guess, truth = tone(aligned), tone(reference)
    log_guess, log_truth = torch.log1p(aligned.clamp_min(0)), torch.log1p(reference)
    log_peak = torch.log1p(reference.max()).clamp_min(1e-6)
    sat = ldr.amax(1, keepdim=True) > saturation_threshold
    return dict(hdr_alignment_scale=float(scale), hdr_gt_p99=float(peak), hdr_log_peak=float(log_peak),
                hdr_mu_psnr=psnr(guess, truth), hdr_mu_ssim=float(ssim(guess, truth)),
                hdr_log_psnr=psnr(log_guess, log_truth, log_peak),
                hdr_log_psnr_saturated=psnr(log_guess, log_truth, log_peak, sat),
                saturated_fraction=float(sat.float().mean()))
