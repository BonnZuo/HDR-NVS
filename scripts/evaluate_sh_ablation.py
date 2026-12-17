"""Evaluate SH ablations in linear RGB, including unclipped HDR and render speed."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset
from hdr_nvs.losses import ssim
from hdr_nvs.renderer import render


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--final', action='store_true')
    args = p.parse_args()
    model, decoder, _, saved = load_checkpoint(args.checkpoint)
    c = saved['config']
    scene = SceneDataset(c['source'], c['max_dimension'], c['image_glob'], c['color_space'],
                         c['white_background'], c['eval_every'], c['seed'], c['initial_points'])
    bg = [1, 1, 1] if c['white_background'] else [0, 0, 0]
    result = {'step': saved['step'], 'color_mode': model.color_mode, 'gaussians': len(model.get_xyz),
              'gaussian_parameters': sum(p.numel() for p in model.parameters()),
              'appearance_parameters_per_gaussian': (0 if model.color_mode == 'full_latent' else 3*(model.max_sh_degree+1)**2) + model.latent_dim,
              'decoder_parameters': sum(p.numel() for p in decoder.parameters()),
              'max_dimension': c['max_dimension'], 'seed': c['seed'], 'splits': {}}
    for split, observations in [('test', scene.test)] + ([('train', scene.train)] if args.final else []):
        rows, values = [], []
        for v in observations:
            pred = render(v.camera, model, decoder, bg)
            target = scene.target(v)
            hdr = pred['hdr'].cpu().numpy()
            if not np.isfinite(hdr).all():
                raise FloatingPointError(f'Nonfinite HDR: {v.camera.name}')
            values.append(hdr.reshape(-1))
            mse = (pred['ldr']-target).square().mean().clamp_min(1e-12)
            rows.append({'view': v.camera.name, 'psnr_linear': float(-10*torch.log10(mse)),
                         'ssim_linear': float(ssim(pred['ldr'], target)),
                         'hdr_max': float(hdr.max()), 'hdr_p99': float(np.percentile(hdr, 99))})
        values = np.concatenate(values)
        result['splits'][split] = {'views': len(rows), 'mean_psnr_linear': float(np.mean([r['psnr_linear'] for r in rows])),
                'mean_ssim_linear': float(np.mean([r['ssim_linear'] for r in rows])),
                'hdr_p99': float(np.percentile(values, 99)), 'hdr_max': float(values.max()), 'per_view': rows}
    if args.final:
        # Resident GPU cameras; ray construction is included, disk/PNG/metric work is excluded.
        cameras = [v.camera.to('cuda') for v in scene.test]
        for i in range(20):
            render(cameras[i % len(cameras)], model, decoder, bg)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for i in range(100):
            render(cameras[i % len(cameras)], model, decoder, bg)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        result['inference'] = {'frames': 100, 'warmup_frames': 20, 'seconds': elapsed,
                               'ms_per_frame': elapsed*10, 'fps': 100/elapsed,
                               'peak_memory_gib': torch.cuda.max_memory_allocated()/1024**3,
                               'scope': 'resident GPU cameras, ray construction + SH + raster + CNN + clamp; no disk/PNG/metrics'}
        result['train_test_psnr_gap'] = result['splits']['train']['mean_psnr_linear']-result['splits']['test']['mean_psnr_linear']
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'splits'}), flush=True)
    print(json.dumps({s: {k: v for k, v in d.items() if k != 'per_view'} for s, d in result['splits'].items()}), flush=True)


if __name__ == '__main__':
    main()
