"""Export unclipped linear HDR arrays and displayable LDR/tonemapped previews."""
import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import torch

from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, linear_to_srgb, srgb_to_linear, load_camera_path, align_hdr_scale
from hdr_nvs.losses import ssim
from hdr_nvs.renderer import render
from hdr_nvs.decoder import build_decoder
from hdr_nvs.training import decoder_enabled
from hdr_nvs.metrics import load_hdr_reference, hdr_metrics


def save_png(path, image, encode_srgb=True):
    if encode_srgb:
        image = linear_to_srgb(image)
    pixels = (image[0].permute(1, 2, 0).clamp(0, 1)*255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--postproc-recurrenthdr", action="store_true")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", help="Optional relocation of the training scene")
    p.add_argument("--split", choices=["train", "test", "all"], default="test")
    p.add_argument("--cameras", help="JSON list of novel OpenCV cameras; see README")
    p.add_argument("--components", action="store_true", help="Also export base/residual arrays and previews")
    p.add_argument('--gt-hdr-dir', help='Evaluation-only paired linear RGB EXRs')
    p.add_argument("--limit", type=int, default=0)
    p.add_argument('--decoder-type', choices=['cnn', 'unet', 'vae', 'cvae', 'recurrent_logev', 'lree_1ev'],
                   help='Optional architecture assertion; defaults to checkpoint architecture')
    p.add_argument('--infer-steps', type=int, help='LREE inference steps; omitted uses training K')
    p.add_argument('--benchmark-repeats', type=int, default=0,
                   help='Time this many warmed render passes per view, excluding export and metrics')
    p.add_argument("--soft-mask-threshold", type=float, help="Explicit inference-only mask threshold override")
    p.add_argument("--soft-mask-sharpness", type=float, help="Explicit inference-only mask sharpness override")
    p.add_argument('--soft-mask-mode', choices=['pixel_max', 'channel'], default='pixel_max',
                   help='Explicit inference-only mask mode override; omitted inherits checkpoint')
    args = p.parse_args()
    model, decoder, _, saved = load_checkpoint(args.checkpoint)
    architecture = decoder.config.get('architecture', 'cnn')
    if args.decoder_type is not None and args.decoder_type != architecture:
        raise ValueError('decoder-type differs from checkpoint architecture')
    if args.infer_steps is not None and (architecture != 'lree_1ev' or not 1 <= args.infer_steps <= 100):
        raise ValueError('infer-steps requires lree_1ev and an integer in [1,100]')
    if args.benchmark_repeats < 0:
        raise ValueError('benchmark-repeats must be nonnegative')
    mode_override = any(a.split('=')[0] == '--soft-mask-mode' for a in sys.argv[1:])
    if args.soft_mask_threshold is not None or args.soft_mask_sharpness is not None or mode_override:
        if architecture not in ('recurrent_logev', 'lree_1ev'):
            raise ValueError('Soft mask overrides require a recurrent decoder')
        dc = dict(decoder.config)
        if args.soft_mask_threshold is not None:
            dc['soft_mask_threshold'] = args.soft_mask_threshold
            if architecture == 'recurrent_logev':
                dc['sat_threshold'] = args.soft_mask_threshold
        if args.soft_mask_sharpness is not None:
            dc['soft_mask_sharpness'] = args.soft_mask_sharpness
        if mode_override:
            dc['soft_mask_mode'] = args.soft_mask_mode
        overridden = build_decoder(**dc).to(model.get_xyz.device)
        overridden.load_state_dict(decoder.state_dict())
        decoder = overridden.eval()
    config = saved["config"]
    if config.get("baseline_supervision") or model.color_mode == "dual_sh_gain":
        decoder.cpu()  # Legacy checkpoint container only; native baselines do not invoke it.
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    background = [1, 1, 1] if config["white_background"] else [0, 0, 0]
    scene, observations = None, []
    if args.cameras:
        cameras = load_camera_path(args.cameras)
    else:
        scene = SceneDataset(args.source or config["source"], config["max_dimension"], config["image_glob"],
                             config["color_space"], config["white_background"], config["eval_every"],
                             config["seed"], config["initial_points"])
        observations = scene.train if args.split == "train" else scene.test
        if args.split == "all":
            observations = scene.train+scene.test
        cameras = [v.camera for v in observations]
    if args.limit > 0:
        cameras, observations = cameras[:args.limit], observations[:args.limit]
    if not cameras:
        raise ValueError("No views selected; use --split train/all or supply --cameras")
    postprocessor = None
    if args.postproc_recurrenthdr:
        if config.get('baseline_supervision') != 'vanilla':
            raise ValueError('Post-processing requires a vanilla checkpoint')
        from hdr_nvs.postprocess import RecurrentHDRPostprocessor
        postprocessor = RecurrentHDRPostprocessor.load()
        torch.manual_seed(config.get("seed", 0))
        torch.cuda.manual_seed_all(config.get("seed", 0))
    perceptual = None
    if args.lpips:
        import lpips
        perceptual = lpips.LPIPS(net='alex', verbose=False).eval()
    def render_frame(camera):
        pred = render(camera, model, decoder, background,
                      enable_specular=decoder_enabled(saved['step'], config) and not config.get('baseline_supervision'),
                      sh_frame=config.get('sh_frame', 'world'), infer_steps=args.infer_steps)
        if postprocessor is not None:
            pred['hdr'] = postprocessor(pred['ldr'])
            pred['specular'] = pred['hdr']-pred['base']
            pred['ldr'] = pred['hdr'].clamp(0, 1)
        return pred
    rows = []
    benchmark_ms = []
    benchmark_peak = 0
    for i, camera in enumerate(cameras):
        if args.benchmark_repeats:
            for _ in range(3):
                render_frame(camera)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(args.benchmark_repeats):
                render_frame(camera)
            torch.cuda.synchronize()
            benchmark_ms.append(1000*(time.perf_counter()-started)/args.benchmark_repeats)
            benchmark_peak = max(benchmark_peak, torch.cuda.max_memory_allocated()/1024**3)
        if perceptual is not None:
            perceptual.cuda()
        prediction = render_frame(camera)
        stem = f"{i:04d}_"+re.sub(r"[^\w.-]", "_", Path(camera.name).stem)
        hdr = prediction["hdr"][0].permute(1, 2, 0).cpu().numpy()
        np.save(output/f"{stem}_hdr.npy", hdr)  # float32, no clipping or per-image normalization
        if args.components:
            for component in ('base', 'specular'):
                value = prediction[component]
                np.save(output/f"{stem}_{component}.npy", value[0].permute(1, 2, 0).cpu().numpy())
                save_png(output/f"{stem}_{component}.png", value.clamp(0, 1))
        save_png(output/f"{stem}_ldr.png", prediction["ldr"])
        save_png(output/f"{stem}_tonemapped.png", prediction["hdr"]/(1+prediction["hdr"]))
        row = {"view": camera.name, "hdr_min": float(hdr.min()), "hdr_max": float(hdr.max())}
        if 'hdr_steps' in prediction:
            previous = prediction['base'] if architecture == 'lree_1ev' else prediction['base'].clamp_min(1e-4)
            row['hdr_step_max'] = [float(previous.max())]
            row['monotonic_violations'] = 0
            row['max_step_gain'] = []
            row['delta_log_mean'] = []
            row['max_step_ev'] = decoder.config['max_step_ev']
            for t, (image, delta, mask) in enumerate(zip(prediction['hdr_steps'], prediction['delta_ev_steps'], prediction['masks']), 1):
                save_png(output/f'{stem}_step{t}_tonemapped.png', image/(1+image))
                np.save(output/f'{stem}_step{t}_delta_log.npy', delta[0].permute(1, 2, 0).cpu().numpy())
                mask_array = mask[0, 0] if mask.shape[1] == 1 else mask[0].permute(1, 2, 0)
                np.save(output/f'{stem}_step{t}_mask.npy', mask_array.cpu().numpy())
                # Fixed scale across all views: black = 0, yellow = configured
                # maximum EV per step. Channels are averaged before display.
                v = delta.mean(dim=1, keepdim=True)/decoder.max_log_increment
                heat = torch.cat((v, v.square(), torch.zeros_like(v)), dim=1)
                save_png(output/f'{stem}_step{t}_ev.png', heat, encode_srgb=False)
                effective = (delta*mask).mean(dim=1, keepdim=True)/decoder.max_log_increment
                effective_heat = torch.cat((effective, effective.square(), torch.zeros_like(effective)), dim=1)
                save_png(output/f'{stem}_step{t}_effective_ev.png', effective_heat, encode_srgb=False)
                row['hdr_step_max'].append(float(image.max()))
                row['monotonic_violations'] += int((image < previous).sum())
                ratio = (torch.where(previous > 0, image/previous.clamp_min(torch.finfo(image.dtype).tiny), 1.)
                         if architecture == 'lree_1ev' else image/previous)
                row['max_step_gain'].append(float(ratio.max()))
                row['delta_log_mean'].append(float(delta.mean()))
                previous = image
        if observations:
            target = scene.target(observations[i])
            mse = (prediction["ldr"]-target).square().mean().clamp_min(1e-12)
            row.update(psnr_linear=float(-10*torch.log10(mse)), ssim_linear=float(ssim(prediction["ldr"], target)))
            if perceptual is not None:
                row['lpips_linear'] = float(perceptual(prediction['ldr']*2-1, target*2-1).mean())
            near_sat = target >= .985
            row['near_saturated_mse'] = float((prediction['ldr']-target).square()[near_sat].mean()) if near_sat.any() else None
            if args.gt_hdr_dir:
                threshold = config['saturation_threshold']
                if config['color_space'] == 'srgb':
                    threshold = float(srgb_to_linear(torch.tensor(threshold)))
                reference = load_hdr_reference(args.gt_hdr_dir, camera.name, target.shape[-2:], target.device)
                row.update(hdr_metrics(prediction['hdr'], reference, target, threshold))
                if perceptual is not None:
                    aligned, _ = align_hdr_scale(prediction['hdr'], reference, target)
                    peak = torch.quantile(reference.flatten(), .99).clamp_min(1e-6)
                    tone = lambda x: torch.log1p(5000*(x/peak).clamp(0, 1))/math.log1p(5000)
                    row['hdr_mu_lpips'] = float(perceptual(tone(aligned)*2-1, tone(reference)*2-1).mean())
            if 'delta_ev_steps' in prediction:
                threshold = config['saturation_threshold']
                if config['color_space'] == 'srgb':
                    threshold = float(srgb_to_linear(torch.tensor(threshold)))
                nonsat = (target.amax(dim=1, keepdim=True) <= threshold).expand_as(target)
                row['nonsat_values'] = int(nonsat.sum())
                row['sat_values'] = int((~nonsat).sum())
                for label, region in [('nonsat', nonsat), ('sat', ~nonsat)]:
                    count = int(region.sum())
                    row[f'{label}_delta_log_mean'] = [float(d[region].mean()) if count else None for d in prediction['delta_ev_steps']]
                    row[f'{label}_effective_ev_mean'] = [float((d*m/math.log(2))[region].mean()) if count else None for d, m in zip(prediction['delta_ev_steps'], prediction['masks'])]
            save_png(output/f"{stem}_target.png", target)
        rows.append(row)
        if perceptual is not None:
            perceptual.cpu()
        del prediction
        if observations:
            del target
            if args.gt_hdr_dir:
                del reference
                if perceptual is not None:
                    del aligned
    summary = {"views": len(rows), "per_view": rows, "decoder_config": decoder.config,
               "decoder_warmup_steps": config.get('decoder_warmup_steps', 0)}
    if architecture == 'lree_1ev':
        summary.update(training_steps=decoder.steps, infer_steps=args.infer_steps or decoder.steps)
    if benchmark_ms:
        summary['inference_benchmark'] = dict(mean_ms=float(np.mean(benchmark_ms)),
            fps=1000/float(np.mean(benchmark_ms)), per_view_ms=benchmark_ms,
            repeats_per_view=args.benchmark_repeats, warmup_per_view=3,
            peak_allocated_gib=benchmark_peak,
            scope='batch=1 rasterization + RecurrentHDR and alignment' if postprocessor else 'batch=1 full render: rasterization + decoder; excludes IO, metrics, data loading')
    if architecture in ('recurrent_logev', 'lree_1ev'):
        summary['step_visualization'] = dict(
            mask_layout='H,W,3 RGB' if decoder.soft_mask_mode == 'channel' else 'H,W single pixel mask',
            ev_heatmap='RGB mean of raw natural-log delta; fixed scale 0..max_step_ev',
            effective_ev_heatmap='RGB mean of delta*mask; fixed scale 0..max_step_ev',
            effective_ev_statistics='Per-channel delta*mask/ln(2); region selection follows existing LDR pixel threshold')
    if observations:
        summary.update(mean_psnr_linear=float(np.mean([r["psnr_linear"] for r in rows])),
                       mean_ssim_linear=float(np.mean([r["ssim_linear"] for r in rows])))
    for key in ('lpips_linear', 'hdr_mu_lpips', 'near_saturated_mse'):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            summary['mean_'+key] = float(np.mean(values))
    if args.gt_hdr_dir:
        if not observations:
            raise ValueError('HDR evaluation requires observed LDR views')
        for key in ('hdr_mu_psnr', 'hdr_mu_ssim', 'hdr_log_psnr', 'hdr_log_psnr_saturated'):
            values = [r[key] for r in rows if r[key] is not None]
            summary['mean_'+key] = float(np.mean(values)) if values else None
        summary['hdr_protocol'] = dict(mu=5000, peak='per-view GT RGB P99; clamp x/P99 to [0,1]',
            alignment='per-view median GT/pred on pixels with all LDR channels in [0.05,0.85]; empty fallback=1',
            log_psnr_peak='log1p(per-view GT maximum), shared for full and saturated regions',
            gt_hdr_dir=str(Path(args.gt_hdr_dir).resolve()))
    (output/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
