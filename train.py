"""Joint Gaussian/decoder training from fixed-exposure multiview images."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from hdr_nvs import GaussianModel, OptimizationConfig, SpecularDecoder
from hdr_nvs.checkpoint import load_checkpoint, save_checkpoint, normalize_checkpoint_config, DISTILL_FIX_DEFAULTS, TWOSTAGE_DEFAULTS
from hdr_nvs.data import SceneDataset, srgb_to_linear, RecurrentHDRPriors
from hdr_nvs.losses import hdr_loss, compute_stepwise_hdr_distill_loss, offline_hdr_loss
from hdr_nvs.renderer import render
from hdr_nvs.decoder import build_decoder
from hdr_nvs.phase2 import PseudoHDR, pseudo_losses, cross_view_loss
from hdr_nvs.training import (apply_decoder_warmup, decoder_enabled, freeze_base_gaussians,
                              base_frozen_at, update_training_learning_rates, should_increase_sh)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-supervision", choices=["vanilla", "offline"], default=None)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--iterations", type=int, default=30000, help="Total step count, including resumed steps")
    initialization = p.add_mutually_exclusive_group()
    initialization.add_argument('--resume', help='Restore full state and original iteration counter')
    initialization.add_argument('--init-checkpoint', help='Initialize weights only, with fresh optimizers and step=0')
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--hidden-dim", "--decoder-hidden", dest="hidden_dim", type=int, default=32)
    p.add_argument("--color-mode", choices=["sh_residual", "full_latent", "sh0_residual", "dual_sh_gain"], default="sh_residual")
    p.add_argument("--decoder", "--decoder-type", dest="decoder", choices=["cnn", "vae", "cvae", "unet", "recurrent_logev", "lree_1ev"], default="cnn")
    p.add_argument("--recurrent-steps", type=int, default=3)
    p.add_argument("--max-step-ev", type=float, default=2.0)
    p.add_argument("--soft-sat-threshold", type=float, default=None, help="Legacy mask threshold alias (legacy sharpness=10 unless explicitly set)")
    p.add_argument("--soft-mask-threshold", type=float, default=0.89)
    p.add_argument("--soft-mask-sharpness", type=float, default=40.0)
    p.add_argument('--soft-mask-mode', choices=['pixel_max', 'channel'], default='pixel_max')
    p.add_argument("--decoder-warmup-steps", type=int, default=0)
    p.add_argument('--prior-dir')
    p.add_argument('--prior-mode', choices=['stepwise', 'final_only'], default='stepwise')
    p.add_argument('--distill-weight', '--beta', type=float, default=.1)
    p.add_argument('--step-weights', type=lambda s: [float(v) for v in s.split(',')], default=[.2, .3, .5])
    p.add_argument('--consensus-start-step', type=int, default=2000, help='0 disables consensus')
    p.add_argument('--consensus-gamma', type=float, default=1.5)
    p.add_argument('--distill-mask-mode', choices=['pixel_any', 'channel'], default='pixel_any')
    p.add_argument('--channel-sat-threshold', type=float, default=.985, help='Linear channel threshold')
    p.add_argument('--base-upper-weight', type=float, default=0.)
    p.add_argument('--detach-base-in-distill', action='store_true')
    p.add_argument('--freeze-base-gs', action='store_true')
    p.add_argument('--freeze-base-after-step', type=int, default=0, help='0 disables automatic base freeze')
    p.add_argument('--prior-target-mode', choices=['native_steps', 'final_progressive', 'ev1_progressive'], default='native_steps')
    p.add_argument('--progressive-caps', type=lambda s: [float(v) for v in s.split(',')], default=[1.5, 3.0])
    p.add_argument("--stage1-steps", type=int, default=0, help="Freeze decoder and latents for these steps")
    p.add_argument("--pseudo-dir", help="RecurrentHDR train-only pseudo-HDR manifest directory")
    p.add_argument("--pseudo-weight", type=float, default=0.0)
    p.add_argument("--lpips-weight", type=float, default=0.0)
    p.add_argument("--lpips-interval", type=int, default=10)
    p.add_argument("--cross-view-weight", type=float, default=0.0)
    p.add_argument("--cross-view-interval", type=int, default=20)
    p.add_argument("--kl-weight", type=float, default=0.0001)
    p.add_argument("--vae-prior-loss-weight", type=float, default=1.0,
                   help="For cVAE, supervise the deployable conditional-prior output")
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--max-dimension", type=int, default=800)
    p.add_argument("--initial-points", type=int, default=10000, help="Maximum initial SfM points; Blender random cloud size")
    p.add_argument("--max-points", type=int, default=1000000)
    p.add_argument("--image-glob", default="*", help="Select ONE exposure if the directory has multiple exposures")
    p.add_argument("--color-space", choices=["srgb", "linear"], default="srgb")
    p.add_argument("--white-background", action="store_true")
    p.add_argument("--eval-every", type=int, default=8, help="COLMAP held-out stride; 0 trains all views")
    p.add_argument("--decoder-lr", type=float, default=0.001)
    p.add_argument("--latent-lr", type=float, default=0.01)
    p.add_argument("--lambda-ssim", type=float, default=0.2)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--saturation-threshold", type=float, default=0.95,
                   help="Threshold in source image color space, converted to linear when needed")
    p.add_argument("--reg-reduction", choices=["mean", "sum"], default="mean")
    p.add_argument("--densify-from", type=int, default=500)
    p.add_argument("--densify-until", type=int, default=15000)
    p.add_argument("--densify-interval", type=int, default=100)
    p.add_argument("--densify-grad-threshold", type=float, default=0.0002)
    p.add_argument("--opacity-reset-interval", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--save-steps", type=int, nargs="*", default=[], help="Additional checkpoint steps")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--legacy-lpips-rng", action="store_true", help="Replay the original full-run LPIPS initialization RNG")
    p.add_argument("--legacy-cross-rng", action="store_true", help="Replay the original full-run cross-view RNG")
    return p


def main():
    args = parser().parse_args()
    flags = {a.split('=')[0] for a in sys.argv[1:]}
    if args.soft_sat_threshold is not None:
        if '--soft-mask-threshold' in flags and args.soft_mask_threshold != args.soft_sat_threshold:
            raise ValueError('Conflicting legacy and new mask thresholds')
        args.soft_mask_threshold = args.soft_sat_threshold
        if '--soft-mask-sharpness' not in flags:
            args.soft_mask_sharpness = 10.0
    if args.resume or args.init_checkpoint:
        # Read architecture metadata before normalizing mode-specific options.
        original = normalize_checkpoint_config(torch.load(args.resume or args.init_checkpoint, map_location="cpu", weights_only=False))["config"]
        architecture_flags = {"color_mode": ("--color-mode",), "hidden_dim": ("--hidden-dim", "--decoder-hidden"),
                              "latent_dim": ("--latent-dim",), "sh_degree": ("--sh-degree",),
                              "decoder": ("--decoder", "--decoder-type"),
                              "recurrent_steps": ("--recurrent-steps",), "max_step_ev": ("--max-step-ev",),
                              "soft_mask_threshold": ("--soft-mask-threshold", "--soft-sat-threshold"),
                              "soft_mask_sharpness": ("--soft-mask-sharpness", "--soft-sat-threshold"),
                              'soft_mask_mode': ('--soft-mask-mode',),
                              "decoder_warmup_steps": ("--decoder-warmup-steps",)}
        if args.resume:
            for key in ('prior_dir', 'prior_mode', 'distill_weight', 'step_weights', 'consensus_start_step', 'consensus_gamma', *DISTILL_FIX_DEFAULTS, *TWOSTAGE_DEFAULTS):
                architecture_flags[key] = ('--distill-weight', '--beta') if key == 'distill_weight' else ('--'+key.replace('_', '-'),)
        else:
            architecture_flags.pop('decoder_warmup_steps')
        for key, flags in architecture_flags.items():
            if not any(a.split("=")[0] in flags for a in sys.argv[1:]):
                setattr(args, key, original.get(key, getattr(args, key)))
    if args.decoder == 'lree_1ev' and not (args.resume or args.init_checkpoint):
        cli_flags = {a.split('=')[0] for a in sys.argv[1:]}
        if '--max-step-ev' not in cli_flags:
            args.max_step_ev = 1.
        if '--soft-mask-mode' not in cli_flags:
            args.soft_mask_mode = 'channel'
        if not cli_flags & {'--soft-mask-threshold', '--soft-sat-threshold'}:
            args.soft_mask_threshold = .90
    if args.decoder == 'lree_1ev' and (args.max_step_ev != 1. or args.soft_mask_mode != 'channel'):
        raise ValueError('lree_1ev requires max-step-ev=1 and soft-mask-mode=channel')
    args.soft_sat_threshold = args.soft_mask_threshold  # retain old config consumers
    if args.freeze_base_after_step < 0:
        raise ValueError('freeze-base-after-step must be nonnegative')
    if args.freeze_base_after_step and args.freeze_base_after_step < max(args.stage1_steps, args.decoder_warmup_steps):
        raise ValueError('Automatic base freeze cannot precede decoder unfreezing')
    if (not np.isfinite([args.channel_sat_threshold, args.base_upper_weight]).all()
            or not 0 <= args.channel_sat_threshold <= 1 or args.base_upper_weight < 0):
        raise ValueError('Invalid channel threshold or base upper weight')
    if args.freeze_base_gs and max(args.stage1_steps, args.decoder_warmup_steps) > 0:
        raise ValueError('freeze-base-gs requires an active decoder throughout (warmup/stage1=0)')
    if (not np.isfinite([args.distill_weight, args.consensus_gamma, *args.step_weights]).all()
            or min(args.distill_weight, args.consensus_gamma, args.consensus_start_step, *args.step_weights) < 0
            or sum(args.step_weights) <= 0):
        raise ValueError('Invalid distillation parameters')
    if args.baseline_supervision == "offline" and not args.prior_dir:
        raise ValueError("Offline supervision requires train-only priors")
    if args.baseline_supervision and (args.latent_dim != 0 or args.decoder_warmup_steps or args.freeze_base_after_step):
        raise ValueError("Native baselines require zero latents and no two-stage schedule")
    if args.prior_dir and args.prior_mode == 'stepwise' and not args.baseline_supervision:
        if args.decoder not in ('recurrent_logev', 'lree_1ev') or len(args.step_weights) != args.recurrent_steps:
            raise ValueError('Stepwise priors require recurrent decoder and one weight per stage')
    if args.color_mode == "full_latent":
        args.alpha = 0.0
        if args.stage1_steps or args.decoder_warmup_steps or args.latent_dim <= 0 or args.decoder != "cnn":
            raise ValueError("full_latent requires CNN, positive latents, and stage1_steps=0")
    if args.color_mode in ("full_latent", "sh0_residual"):
        args.sh_degree = 0
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-capable PyTorch and gsplat installation")
    if min(args.iterations, args.initial_points, args.max_points, args.densify_interval,
           args.save_every, args.log_every, args.lpips_interval, args.cross_view_interval) <= 0 or args.initial_points > args.max_points:
        raise ValueError("Counts/intervals must be positive and initial_points <= max_points")
    if min(args.stage1_steps, args.decoder_warmup_steps) < 0 or min(args.pseudo_weight, args.lpips_weight, args.cross_view_weight, args.kl_weight, args.vae_prior_loss_weight) < 0:
        raise ValueError("Stage length and loss weights must be nonnegative")
    if (args.pseudo_weight or args.lpips_weight or args.decoder in ('vae','cvae')) and not args.pseudo_dir:
        raise ValueError("Pseudo-supervision and VAE require --pseudo-dir")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["decoder_type"] = args.decoder
    config["decoder_hidden"] = args.hidden_dim
    config["source"] = str(Path(args.source).resolve())
    if args.pseudo_dir:
        config["pseudo_dir"] = str(Path(args.pseudo_dir).resolve())
    if args.prior_dir:
        config['prior_dir'] = str(Path(args.prior_dir).resolve())
    scene = SceneDataset(args.source, args.max_dimension, args.image_glob, args.color_space,
                         args.white_background, args.eval_every, args.seed, args.initial_points)
    pseudo_dataset = PseudoHDR(args.pseudo_dir, scene, config) if args.pseudo_dir else None
    priors = RecurrentHDRPriors(args.prior_dir, scene, args.recurrent_steps, args.max_step_ev,
                               args.prior_target_mode, args.progressive_caps) if args.prior_dir else None
    perceptual = None
    if args.lpips_weight:
        import lpips
        if args.legacy_lpips_rng:
            perceptual = lpips.LPIPS(net='alex', verbose=False).cuda().eval().requires_grad_(False)
        else:
            # LPIPS constructs a randomly initialized backbone before loading
            # weights. Keep its initialization out of the training RNG stream.
            with torch.random.fork_rng(devices=[]):
                perceptual = lpips.LPIPS(net='alex', verbose=False).cuda().eval().requires_grad_(False)
    start = 0
    if args.resume:
        model, decoder, decoder_optimizer, checkpoint = load_checkpoint(args.resume, training=True, restore_rng=True)
        start = checkpoint["step"]
        # Reject a silent change of the observation model when resuming.
        for key in ("source", "image_glob", "color_space", "white_background", "max_dimension", "eval_every",
                    "lambda_ssim", "alpha", "saturation_threshold", "reg_reduction", "seed", "stage1_steps",
                    "pseudo_dir", "pseudo_weight", "lpips_weight", "lpips_interval", "cross_view_weight",
                    "cross_view_interval", "kl_weight", "vae_prior_loss_weight", "decoder", "color_mode", "decoder_warmup_steps",
                    'prior_dir', 'prior_mode', 'distill_weight', 'step_weights', 'consensus_start_step', 'consensus_gamma',
                    *DISTILL_FIX_DEFAULTS, *TWOSTAGE_DEFAULTS, 'soft_mask_mode'):
            old = checkpoint["config"].get(key, {"stage1_steps":0, "pseudo_dir":None, "pseudo_weight":0.0,
                    "lpips_weight":0.0, "lpips_interval":10, "cross_view_weight":0.0,
                    "cross_view_interval":20, "kl_weight":0.0001, "vae_prior_loss_weight":1.0, "decoder":"cnn", "color_mode":"sh_residual"}.get(key))
            if old != config[key]:
                raise ValueError(f"Resume configuration differs at {key}; use the original setting")
        for key in ('legacy_lpips_rng', 'legacy_cross_rng'):
            if key in checkpoint['config'] and checkpoint['config'][key] != config[key]:
                raise ValueError(f"Resume configuration differs at {key}; use the original setting")
        if args.decoder in ('recurrent_logev', 'lree_1ev'):
            for key in ('recurrent_steps', 'max_step_ev', 'soft_mask_threshold', 'soft_mask_sharpness', 'soft_mask_mode'):
                if checkpoint['config'].get(key) != config[key]:
                    raise ValueError(f"Resume configuration differs at {key}; use the original setting")
        config["latent_dim"], config["hidden_dim"] = model.latent_dim, decoder.config["hidden_dim"]
        config["decoder_hidden"] = config["hidden_dim"]
        config["sh_degree"] = model.max_sh_degree
        if args.freeze_base_after_step:
            config['decoder_lr_initial'] = checkpoint['config'].get('decoder_lr_initial', checkpoint['config']['decoder_lr'])
            config['decoder_lr'] = config['decoder_lr_initial']
        else:
            config["decoder_lr"] = decoder_optimizer.param_groups[0]["lr"]
    elif args.init_checkpoint:
        model, decoder, _, initialized = load_checkpoint(args.init_checkpoint, training=False)
        actual = dict(latent_dim=model.latent_dim, hidden_dim=decoder.config['hidden_dim'],
                      color_mode=model.color_mode, sh_degree=model.max_sh_degree,
                      decoder=decoder.config.get('architecture', 'cnn'))
        if actual['decoder'] in ('recurrent_logev', 'lree_1ev'):
            actual.update(recurrent_steps=decoder.steps, max_step_ev=decoder.config['max_step_ev'],
                          soft_mask_threshold=decoder.soft_mask_threshold,
                          soft_mask_sharpness=decoder.soft_mask_sharpness, soft_mask_mode=decoder.soft_mask_mode)
        for key, value in actual.items():
            if config[key] != value:
                raise ValueError(f'Initialization architecture differs at {key}')
        model.training_setup(OptimizationConfig(max_steps=args.iterations, latent_lr_init=args.latent_lr,
                                                latent_lr_final=args.latent_lr*.1))
        decoder.train()
        decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=args.decoder_lr)
        config['initialization_step'] = initialized['step']
        config['init_checkpoint'] = str(Path(args.init_checkpoint).resolve())
    else:
        model = GaussianModel(args.sh_degree, args.latent_dim, color_mode=args.color_mode)
        selection = torch.randperm(len(scene.points))[:args.initial_points]
        model.create_from_pcd(scene.points[selection], scene.colors[selection], scene.extent)
        model.training_setup(OptimizationConfig(max_steps=args.iterations, latent_lr_init=args.latent_lr,
                                                latent_lr_final=args.latent_lr*0.1))
        decoder_kwargs = {"initial_residual": 0.25 if args.color_mode == "full_latent" else 0.01} if args.decoder == "cnn" else {}
        if args.decoder in ('recurrent_logev', 'lree_1ev'):
            decoder_kwargs = dict(steps=args.recurrent_steps, max_step_ev=args.max_step_ev,
                                  soft_mask_threshold=args.soft_mask_threshold,
                                  soft_mask_sharpness=args.soft_mask_sharpness, soft_mask_mode=args.soft_mask_mode)
        decoder = build_decoder(args.decoder, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim,
                                **decoder_kwargs).cuda()
        decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=args.decoder_lr)
    if start >= args.iterations:
        raise ValueError("Checkpoint already reached the requested total iterations")
    if args.freeze_base_after_step:
        config.setdefault('decoder_lr_initial', args.decoder_lr)
    if base_frozen_at(start+1, config):
        freeze_base_gaussians(model)
    config["optimization"] = asdict(model.optimization_config)
    (output/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    background = [1, 1, 1] if args.white_background else [0, 0, 0]
    threshold = args.saturation_threshold
    if args.color_space == "srgb":
        threshold = srgb_to_linear(torch.tensor(threshold)).item()
    print(json.dumps({"train_views": len(scene.train), "test_views": len(scene.test),
                      "initial_gaussians": len(model.get_xyz), "start": start}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    checkpoint_seconds = 0.0
    metrics_path = output/"train_metrics.jsonl"
    with metrics_path.open("a" if args.resume else "w") as log:
        for step in range(start+1, args.iterations+1):
            base_frozen = base_frozen_at(step, config)
            if base_frozen:
                freeze_base_gaussians(model)
            update_training_learning_rates(model, decoder_optimizer, step, config)
            warming = apply_decoder_warmup(model, decoder, step, args.decoder_warmup_steps)
            stage2 = decoder_enabled(step, config)
            freeze_until = max(args.stage1_steps, args.decoder_warmup_steps)
            if freeze_until:
                # Start latent decay at unfreezing, not during the frozen warm-up.
                if args.stage1_steps and step == freeze_until+1:
                    # Also repairs older stage-1 checkpoints that initialized
                    # Adam with all-zero latent gradients before this fix.
                    model.optimizer.state.pop(model._specular_latents, None)
            if should_increase_sh(step, model, stage2, config):
                model.oneupSHdegree()
            observation = random.choice(scene.train)
            target = scene.target(observation)
            pseudo = pseudo_dataset.get(observation, target.device) if stage2 and pseudo_dataset else None
            do_cross = stage2 and args.cross_view_weight > 0 and step % args.cross_view_interval == 0 and len(scene.train)>1
            prediction = render(observation.camera, model, decoder, background, enable_specular=stage2 and not args.baseline_supervision,
                                with_depth=do_cross, posterior_target=pseudo if args.decoder in ('vae','cvae') else None,
                                detach_base_in_distill=args.detach_base_in_distill and priors is not None and stage2)
            losses = hdr_loss(prediction, target, args.lambda_ssim, args.alpha, threshold, args.reg_reduction,
                              regularize=not warming and not args.baseline_supervision, distill_mask_mode=args.distill_mask_mode,
                              channel_sat_threshold=args.channel_sat_threshold, base_upper_weight=args.base_upper_weight)
            if args.baseline_supervision == "offline":
                teacher = priors.get(observation, target.device)[-1]
                losses = offline_hdr_loss(prediction['hdr'], teacher, args.lambda_ssim)
            if priors is not None and not args.baseline_supervision:
                teachers = priors.get(observation, target.device) if stage2 else None
                losses['distill'] = compute_stepwise_hdr_distill_loss(
                    prediction, teachers, target, step, max(args.decoder_warmup_steps, args.stage1_steps),
                    args.prior_mode, args.step_weights, args.consensus_start_step, args.consensus_gamma, threshold,
                    distill_mask_mode=args.distill_mask_mode, channel_sat_threshold=args.channel_sat_threshold,
                    detach_base_in_distill=args.detach_base_in_distill)
                losses['total'] = losses['total']+args.distill_weight*losses['distill']
            if stage2 and pseudo is not None:
                pl1, plp = pseudo_losses(prediction, target, pseudo, threshold,
                                         perceptual if step % args.lpips_interval == 0 else None)
                losses['pseudo_l1'], losses['pseudo_lpips'] = pl1, plp
                losses['total'] = losses['total']+args.pseudo_weight*pl1+args.lpips_weight*plp
            if stage2 and args.decoder in ('vae','cvae'):
                losses['kl'] = decoder.kl_loss
                losses['total'] = losses['total']+args.kl_weight*decoder.kl_loss
            if stage2 and args.decoder == 'cvae':
                prior_hdr = prediction['base']+decoder.prior_output
                prior_prediction = {'base':prediction['base'], 'specular':decoder.prior_output,
                                    'hdr':prior_hdr, 'ldr':prior_hdr.clamp(0,1)}
                prior_recon = hdr_loss(prior_prediction, target, args.lambda_ssim, args.alpha, threshold, args.reg_reduction,
                                      distill_mask_mode=args.distill_mask_mode, channel_sat_threshold=args.channel_sat_threshold)['total']
                prior_pseudo, _ = pseudo_losses(prior_prediction, target, pseudo, threshold)
                losses['prior_reconstruction'] = prior_recon
                losses['total'] = losses['total']+args.vae_prior_loss_weight*(prior_recon+args.pseudo_weight*prior_pseudo)
            cross_count = 0
            if do_cross:
                others = [view for view in scene.train if view is not observation]
                if args.legacy_cross_rng:
                    other = random.choice(others)
                    cross_generator = None
                else:
                    other = others[(args.seed + step//args.cross_view_interval) % len(others)]
                    cross_generator = torch.Generator(device=model.get_xyz.device)
                    cross_generator.manual_seed(args.seed + step)
                cross, cross_count = cross_view_loss(model, decoder, observation.camera, target, prediction,
                    other.camera, scene.target(other), background, threshold, generator=cross_generator)
                losses['cross_view'] = cross
                losses['total'] = losses['total']+args.cross_view_weight*cross
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            losses["total"].backward()
            # Check every iteration, including densification boundaries. No
            # clipping or replacement hides numerical failures in this pilot.
            gradients = [p.grad for module in (model, decoder) for p in module.parameters() if p.grad is not None]
            finite = [torch.isfinite(g).all() for g in gradients]
            finite += [torch.isfinite(prediction['hdr']).all()]
            finite += [torch.isfinite(v).all() for v in prediction.get('delta_ev_steps', [])]
            if not torch.stack(finite).all():
                raise FloatingPointError(f"Non-finite prediction or gradient at step {step}")
            if 'hdr_steps' in prediction:
                initial = prediction['base'] if args.decoder == 'lree_1ev' else prediction['base'].clamp_min(1e-4)
                sequence = [initial, *prediction['hdr_steps']]
                if any(bool((b.detach() < a.detach()).any()) for a, b in zip(sequence, sequence[1:])):
                    raise FloatingPointError(f'Monotonicity violation at step {step}')
            if not stage2:
                # Slicing RGB from a shared RGB+latent raster can produce a
                # zero tensor rather than None; do not advance latent Adam.
                model._specular_latents.grad = None
            latent_grad = model._specular_latents.grad
            latent_grad_norm = float(latent_grad.norm()) if latent_grad is not None else 0.0
            geometry_grad_norm = float(model._xyz.grad.norm()) if model._xyz.grad is not None else 0.0
            decoder_grad_norm = (sum(float(p.grad.norm()) for p in decoder.parameters() if p.grad is not None)
                                 if args.freeze_base_after_step else 0.)
            with torch.no_grad():
                radii = prediction["info"]["radii"][0]
                if radii.ndim > 1:
                    radii = radii.amax(-1)
                visible = radii > 0
                if not base_frozen and step < args.densify_until:
                    model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], radii[visible].float())
                    c = observation.camera
                    model.add_densification_stats(prediction["info"]["means2d"], visible, c.width, c.height)
            # Apply gradients before topology changes replace Parameter objects.
            model.optimizer.step()
            if stage2:
                decoder_optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            decoder_optimizer.zero_grad(set_to_none=True)
            if not base_frozen and args.densify_from <= step < args.densify_until and step % args.densify_interval == 0:
                model.densify_and_prune(args.densify_grad_threshold, 0.005, scene.extent, max_points=args.max_points)
            if not base_frozen and 0 < step < args.densify_until and args.opacity_reset_interval > 0 and step % args.opacity_reset_interval == 0:
                model.reset_opacity()
            if not torch.stack([torch.isfinite(p).all() for module in (model, decoder) for p in module.parameters()]).all():
                raise FloatingPointError(f"Non-finite parameter after update/topology change at step {step}")
            if step == start+1 or step % args.log_every == 0 or step == args.iterations or (args.decoder_warmup_steps and step in (args.decoder_warmup_steps, args.decoder_warmup_steps+1)) or (args.freeze_base_after_step and step in (args.freeze_base_after_step, args.freeze_base_after_step+1)):
                row = {"step": step, **{k: float(v.detach()) for k, v in losses.items()},
                       "gaussians": len(model.get_xyz), "hdr_max": float(prediction["hdr"].detach().max()),
                       "stage": 2 if stage2 else 1, "latent_grad_norm": latent_grad_norm,
                       "decoder_warmup": warming,
                       "geometry_grad_norm": geometry_grad_norm,
                       "cross_view_points": cross_count,
                       "peak_memory_gib": torch.cuda.max_memory_allocated()/1024**3,
                       "elapsed_seconds": time.perf_counter()-started,
                       "training_seconds": time.perf_counter()-started-checkpoint_seconds}
                if args.base_upper_weight or args.freeze_base_gs or args.distill_mask_mode == 'channel':
                    row['base_max'] = float(prediction['base'].detach().max())
                    row['base_over_one_fraction'] = float((prediction['base'].detach() > 1).float().mean())
                row['nonfinite_count'] = 0
                if args.freeze_base_after_step:
                    row.update(base_frozen=base_frozen, active_sh_degree=model.active_sh_degree,
                        latent_lr=next(g['lr'] for g in model.optimizer.param_groups if g['name'] == 'specular_latents'),
                        decoder_lr=decoder_optimizer.param_groups[0]['lr'],
                        decoder_grad_norm=decoder_grad_norm)
                if 'hdr_steps' in prediction:
                    row['hdr_step_max'] = [float(prediction['base'].detach().clamp_min(1e-4).max())] + [float(x.detach().max()) for x in prediction['hdr_steps']]
                    row['delta_log_mean'] = [float(x.detach().mean()) for x in prediction['delta_ev_steps']]
                log.write(json.dumps(row)+"\n")
                log.flush()
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step in args.save_steps or step == args.iterations:
                torch.cuda.synchronize()
                save_started = time.perf_counter()
                save_checkpoint(output/f"checkpoint_{step:06d}.pt", model, decoder, decoder_optimizer, step, config)
                checkpoint_seconds += time.perf_counter()-save_started
    model.save_ply(output/"point_cloud.ply")


if __name__ == "__main__":
    main()
