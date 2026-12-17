import torch
import torch.nn.functional as F


def saturation_mask(target, mode='pixel_any', pixel_threshold=.890005, channel_threshold=.985):
    """Native tensors are NCHW; channel mode is the NCHW equivalent of NHWC RGB masks."""
    if mode == 'pixel_any':
        return (target.amax(dim=1, keepdim=True) > pixel_threshold).to(target.dtype)
    if mode == 'channel':
        if not 0 <= channel_threshold <= 1:
            raise ValueError('Invalid linear channel saturation threshold')
        return (target >= channel_threshold).to(torch.float32)
    raise ValueError('Unknown distillation mask mode')


def base_upper_loss(base):
    return F.relu(base-1.).mean()


def consensus_weights(prediction, target, gamma=1.5, minimum=.1):
    return torch.exp(-gamma*(torch.log1p(prediction.detach().clamp_min(0))-
                             torch.log1p(target.detach().clamp_min(0))).abs()).clamp(minimum, 1.)


def compute_stepwise_hdr_distill_loss(prediction, priors, target, step,
                                    decoder_warmup_steps=0, prior_mode='stepwise',
                                    step_weights=(.2, .3, .5), consensus_start_step=2000,
                                    consensus_gamma=1.5, saturation_threshold=.890005,
                                    epsilon=1e-3, distill_mask_mode='pixel_any',
                                    channel_sat_threshold=.985, detach_base_in_distill=False):
    zero = prediction['hdr'].sum()*0
    if step <= decoder_warmup_steps or priors is None:
        return zero
    if detach_base_in_distill and 'distill_hdr' not in prediction:
        raise ValueError('Base-detached distillation requires renderer distill outputs')
    prefix = 'distill_' if detach_base_in_distill else ''
    if prior_mode == 'final_only':
        images, teachers, weights = [prediction[prefix+'hdr']], [priors[-1]], [1.]
    elif prior_mode == 'stepwise':
        images, teachers, weights = prediction[prefix+'hdr_steps'], priors, step_weights
        if not len(images) == len(teachers) == len(weights):
            raise ValueError('Stage counts and step weights must match')
    else:
        raise ValueError('Unknown prior mode')
    sat = saturation_mask(target, distill_mask_mode, saturation_threshold, channel_sat_threshold)
    if not sat.any():
        return zero
    total = zero
    for image, teacher, weight in zip(images, teachers, weights):
        if image.shape != teacher.shape or image.shape != target.shape:
            raise ValueError('Distillation tensors must have equal shapes')
        residual = torch.log1p(image.clamp_min(0))-torch.log1p(teacher.detach().clamp_min(0))
        confidence = (consensus_weights(image, teacher, consensus_gamma)
                      if consensus_start_step > 0 and step >= consensus_start_step else 1.)
        robust = torch.sqrt(residual.square()+epsilon**2)-epsilon
        # Legacy counts pixels; channel mode counts each selected RGB element.
        total = total+weight*(sat*confidence*robust).sum()/(sat.sum()+1e-6)
    return total


def ssim(x, y, window_size=11):
    """Local Gaussian SSIM, data range 1; supports small images and batches."""
    size = min(window_size, x.shape[-2], x.shape[-1])
    if size % 2 == 0:
        size -= 1
    coords = torch.arange(size, dtype=x.dtype, device=x.device)-(size-1)/2
    kernel = torch.exp(-coords.square()/(2*1.5**2))
    kernel = kernel/kernel.sum()
    window = (kernel[:, None]*kernel[None, :]).expand(x.shape[1], 1, size, size)
    def avg(t):
        return F.conv2d(t, window, groups=x.shape[1], padding=size//2)
    mx, my = avg(x), avg(y)
    vx, vy, cov = avg(x*x)-mx*mx, avg(y*y)-my*my, avg(x*y)-mx*my
    score = ((2*mx*my+0.01**2)*(2*cov+0.03**2) /
             ((mx*mx+my*my+0.01**2)*(vx+vy+0.03**2)))
    return score.mean()


def offline_hdr_loss(prediction, teacher, lambda_ssim=0.2):
    """Native 3DGS supervision in log radiance, retaining values above one."""
    if prediction.shape != teacher.shape or not 0 <= lambda_ssim <= 1:
        raise ValueError('Invalid HDR tensors or SSIM weight')
    pred_log = torch.log1p(prediction.clamp_min(0))
    teacher_log = torch.log1p(teacher.clamp_min(0))
    l1 = F.l1_loss(pred_log, teacher_log)
    structural = 1-ssim(pred_log, teacher_log)
    return {'total': (1-lambda_ssim)*l1+lambda_ssim*structural, 'l1': l1, 'dssim': structural}


def hdr_loss(prediction, target, lambda_ssim=0.2, alpha=0.05,
             saturation_threshold=0.95, regularization_reduction="mean", regularize=True,
             distill_mask_mode='pixel_any', channel_sat_threshold=.985, base_upper_weight=0.):
    """A pixel is saturated if ANY RGB channel exceeds the threshold.

    Mean regularization is resolution-independent. 'sum' reproduces the literal
    sum in the design, whose effective alpha grows with image resolution.
    """
    if target.shape != prediction["ldr"].shape or target.ndim != 4 or target.shape[1] != 3:
        raise ValueError("Target and prediction must have equal [B,3,H,W] shapes")
    if not 0 <= lambda_ssim <= 1 or alpha < 0 or not 0 <= saturation_threshold <= 1:
        raise ValueError("Invalid loss weights or saturation threshold")
    if not torch.isfinite(torch.tensor(base_upper_weight)) or base_upper_weight < 0:
        raise ValueError('Invalid base upper weight')
    sat = saturation_mask(target, distill_mask_mode, saturation_threshold, channel_sat_threshold)
    l1_image = (torch.where(sat > .5, prediction['hdr'].clamp(0, 1), prediction['hdr'])
                if distill_mask_mode == 'channel' else prediction['ldr'])
    l1 = F.l1_loss(l1_image, target)
    structural = 1-ssim(prediction["ldr"], target)
    mask = 1-sat
    reconstruction = (1-lambda_ssim)*l1 + lambda_ssim*structural
    upper = base_upper_loss(prediction['base']) if base_upper_weight else None
    def add_upper(losses):
        if upper is not None:
            losses['base_upper'] = upper
            losses['total'] = losses['total']+base_upper_weight*upper
        return losses
    if not regularize:
        return add_upper({"total": reconstruction, "reconstruction": reconstruction,
                "l1": l1, "dssim": structural, "saturated_fraction": 1-mask.mean()})
    # Average over recurrent steps, retaining the original mean/sum convention.
    penalty = (torch.stack([mask*delta for delta in prediction['delta_ev_steps']]).mean(0)
               if 'delta_ev_steps' in prediction else mask*prediction["specular"])
    if regularization_reduction == "mean":
        regularization = penalty.mean()
    elif regularization_reduction == "sum":
        regularization = penalty.sum()
    else:
        raise ValueError("regularization_reduction must be mean or sum")
    return add_upper({"total": reconstruction+alpha*regularization, "reconstruction": reconstruction,
            "l1": l1, "dssim": structural, "regularization": regularization,
            "saturated_fraction": 1-mask.mean()})
