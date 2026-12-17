import math
import torch
import torch.nn.functional as F

from .math_utils import eval_sh


def render(camera, gaussians, decoder, background=None, enable_specular=True, with_depth=False, posterior_target=None, sh_frame='world', detach_base_in_distill=False, infer_steps=None):
    """Single shared alpha-compositing pass for RGB + arbitrary latent channels."""
    from gsplat import rasterization
    if gaussians.get_xyz.device.type != "cuda":
        raise ValueError("gsplat rendering requires CUDA; CPU tests cover the other modules")
    camera = camera.to(gaussians.get_xyz.device)
    full_latent = gaussians.color_mode == "full_latent"
    if full_latent:
        if not enable_specular:
            raise ValueError("full_latent requires the decoder at every step")
        features = gaussians.get_specular_latents.contiguous()
    else:
        directions = F.normalize(gaussians.get_xyz-camera.center, dim=-1)
        if sh_frame == 'camera':
            directions = directions @ camera.world_to_camera[:3, :3].T
        elif sh_frame != 'world':
            raise ValueError('sh_frame must be world or camera')
        rgb = (eval_sh(gaussians.active_sh_degree, gaussians.get_features, directions)+0.5).clamp_min(0)
        if gaussians.color_mode == "dual_sh_gain":
            gain_sh = torch.cat((gaussians._gain_dc, gaussians._gain_rest), dim=1)
            g = (F.softplus(eval_sh(gaussians.max_sh_degree, gain_sh, directions))-math.log(2)).clamp(0, 6*math.log(2)) if enable_specular else torch.zeros_like(rgb)
            features = torch.cat((rgb, rgb*torch.exp(g)), dim=-1).contiguous()
        else:
            features = torch.cat((rgb, gaussians.get_specular_latents), dim=-1).contiguous()
    bg = features.new_zeros(1, features.shape[-1])
    if background is not None and not full_latent:
        bg[0, :3] = torch.as_tensor(background, device=bg.device, dtype=bg.dtype)
        if gaussians.color_mode == "dual_sh_gain":
            bg[0, 3:6] = bg[0, :3]
    output, alpha, info = rasterization(
        means=gaussians.get_xyz, quats=gaussians.get_rotation,
        scales=gaussians.get_scaling, opacities=gaussians.get_opacity[:, 0],
        colors=features, viewmats=camera.world_to_camera[None], Ks=camera.intrinsics[None],
        width=camera.width, height=camera.height, backgrounds=bg,
        sh_degree=None, packed=False, render_mode="RGB+ED" if with_depth else "RGB", channel_chunk=32,
    )
    if info["means2d"].requires_grad:
        info["means2d"].retain_grad()
    if full_latent:
        base = output.new_zeros(1, 3, camera.height, camera.width)
        latent = output[..., :gaussians.latent_dim].permute(0, 3, 1, 2)
    else:
        base = output[..., :3].permute(0, 3, 1, 2)
        latent = output[..., 3:3+gaussians.latent_dim].permute(0, 3, 1, 2)
    recurrent = {}
    decode_rng = ((torch.get_rng_state(), torch.cuda.get_rng_state(base.device))
                  if detach_base_in_distill and enable_specular and decoder.latent_dim == 0 else None)
    loop_kwargs = {'infer_steps': infer_steps} if infer_steps is not None else {}
    if infer_steps is not None and decoder.config.get('architecture') != 'lree_1ev':
        raise ValueError('infer_steps requires lree_1ev')
    if gaussians.color_mode == "dual_sh_gain":
        hdr = output[..., 3:6].permute(0, 3, 1, 2)
        specular = hdr-base
    elif enable_specular and decoder.config.get('architecture') in ('recurrent_logev', 'lree_1ev'):
        if full_latent:
            raise ValueError('Recurrent decoders require a rendered base RGB')
        recurrent = decoder(base, latent, camera.rays(), **loop_kwargs)
        hdr = recurrent['hdr']
        specular = hdr-base
    else:
        specular = decoder(latent, camera.rays(), base=base, posterior_target=posterior_target) if enable_specular else torch.zeros_like(base)
        hdr = base + specular
    distillation = {}
    if enable_specular and detach_base_in_distill:
        # Recompute decoding only, sharing rasterized features. SH color has no
        # path through latent channels; geometry can still receive latent gradients.
        if recurrent:
            detached = decoder(base.detach(), latent, camera.rays(), **loop_kwargs)
            distillation = dict(distill_hdr=detached['hdr'], distill_hdr_steps=detached['hdr_steps'])
        elif decoder.latent_dim:
            distillation['distill_hdr'] = base.detach()+specular
        else:
            # Zero-latent decoders condition on base RGB. Preserve VAE side state
            # and the sampled noise for an equal-valued, base-detached forward.
            attrs = {k: getattr(decoder, k) for k in ('kl_loss', 'prior_output') if hasattr(decoder, k)}
            with torch.random.fork_rng(devices=[base.device]):
                torch.set_rng_state(decode_rng[0])
                torch.cuda.set_rng_state(decode_rng[1], base.device)
                detached_specular = decoder(latent, camera.rays(), base=base.detach(), posterior_target=posterior_target)
            for key, value in attrs.items():
                setattr(decoder, key, value)
            distillation['distill_hdr'] = base.detach()+detached_specular
    return {"base": base, "latent": latent, "specular": specular,
            "hdr": hdr, "ldr": hdr.clamp(0, 1),
            "alpha": alpha.permute(0, 3, 1, 2), "info": info,
            "depth": output[..., -1:].permute(0, 3, 1, 2) if with_depth else None,
            **recurrent, **distillation}
