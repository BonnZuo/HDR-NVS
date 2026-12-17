"""Aggregate completed SH experiments, convergence curves and view/component contact sheets."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from run_sh_ablations import VARIANTS


def main():
    out = ROOT/'outputs/sh_ablation_report'
    out.mkdir(parents=True, exist_ok=True)
    all_runs = []
    for label, mode, latent, hidden, alpha, name in VARIANTS:
        d = ROOT/'outputs'/name
        final = json.loads((d/'eval_010000.json').read_text())
        curve = [json.loads(p.read_text()) for p in sorted(d.glob('eval_*.json'))]
        logs = [json.loads(line) for line in (d/'train_metrics.jsonl').read_text().splitlines()]
        temporal = json.loads((d/'novel_renders/temporal_metrics.json').read_text())
        row = {'experiment': label, 'color_mode': mode, 'directory': str(d),
               'test_psnr_500': next(v['splits']['test']['mean_psnr_linear'] for v in curve if v['step'] == 500),
               'test_psnr_2000': next(v['splits']['test']['mean_psnr_linear'] for v in curve if v['step'] == 2000),
               'test_psnr_2500': next(v['splits']['test']['mean_psnr_linear'] for v in curve if v['step'] == 2500),
               'test_psnr_10000': final['splits']['test']['mean_psnr_linear'],
               'test_ssim_10000': final['splits']['test']['mean_ssim_linear'],
               'train_psnr_10000': final['splits']['train']['mean_psnr_linear'],
               'train_test_gap': final['train_test_psnr_gap'], 'gaussians': final['gaussians'],
               'gaussian_parameters': final['gaussian_parameters'], 'decoder_parameters': final['decoder_parameters'],
               'appearance_dim': final['appearance_parameters_per_gaussian'],
               'peak_memory_gib': max(v['peak_memory_gib'] for v in logs),
               'training_ms_per_iteration': logs[-1]['training_seconds']/10000*1000,
               'training_seconds': logs[-1]['training_seconds'],
               'inference_fps': final['inference']['fps'],
               'test_hdr_p99': final['splits']['test']['hdr_p99'], 'test_hdr_max': final['splits']['test']['hdr_max'],
               'trajectory_warp_l1': temporal['mean_warp_l1_linear_ldr'],
               'trajectory_mean_valid_pixels': float(np.mean([r['valid_pixels'] for r in temporal['per_pair']])),
               'curve': curve, 'train_log': logs}
        hdr_values = np.concatenate([np.load(p).reshape(-1) for p in sorted((d/'test_renders').glob('*_hdr.npy'))])
        spec_values = np.concatenate([np.load(p).reshape(-1) for p in sorted((d/'test_renders').glob('*_specular.npy'))])
        row['mean_test_specular'] = float(spec_values.mean())
        row['specular_to_hdr_sum_ratio'] = float(spec_values.sum(dtype=np.float64)/hdr_values.sum(dtype=np.float64))
        all_runs.append(row)
    (out/'summary.json').write_text(json.dumps(all_runs, indent=2)+'\n')
    keys = [k for k in all_runs[0] if k not in ('curve', 'train_log')]
    with (out/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in all_runs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r in all_runs:
        label = f"{r['experiment']}: {r['color_mode']}"
        curve, logs = r['curve'], r['train_log']
        axes[0, 0].plot([v['step'] for v in curve], [v['splits']['test']['mean_psnr_linear'] for v in curve], 'o-', label=label)
        axes[0, 1].plot([v['step'] for v in curve], [v['splits']['test']['mean_ssim_linear'] for v in curve], 'o-', label=label)
        axes[1, 0].plot([v['step'] for v in logs], [v['reconstruction'] for v in logs], label=label)
        axes[1, 1].plot([v['step'] for v in logs], [v['gaussians'] for v in logs], label=label)
    titles = ['Held-out PSNR (linear clipped RGB)', 'Held-out SSIM (linear clipped RGB)',
              'Train reconstruction loss (sampled views)', 'Gaussian count']
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel('Training step')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[1, 0].set_yscale('log')
    fig.tight_layout()
    fig.savefig(out/'convergence.png', dpi=180)
    fig.savefig(out/'convergence.pdf')
    plt.close(fig)
    # Same held-out camera for every group; sRGB previews share an exposure mapping.
    first = ROOT/'outputs'/VARIANTS[0][-1]/'test_renders'
    names = [p.name.removesuffix('_ldr.png') for p in sorted(first.glob('*_ldr.png'))]
    cell = 300
    sheet = Image.new('RGB', (cell*4, (cell+30)*len(names)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, stem in enumerate(names):
        for j, label in enumerate(['Target', 'A: SH3', 'B: full latent', 'C: SH0']):
            if j == 0:
                file = first/(stem+'_target.png')
            else:
                file = ROOT/'outputs'/VARIANTS[j-1][-1]/'test_renders'/(stem+'_ldr.png')
            im = Image.open(file).convert('RGB')
            im.thumbnail((cell, cell))
            sheet.paste(im, (j*cell, i*(cell+30)+30))
            draw.text((j*cell+8, i*(cell+30)+8), f'{label} | {stem}', fill='black')
    sheet.save(out/'heldout_comparison.png')
    sheet = Image.new('RGB', (cell*3, (cell+30)*3), 'white')
    draw = ImageDraw.Draw(sheet)
    stem = names[0]
    for i, (_, mode, _, _, _, name) in enumerate(VARIANTS):
        for j, component in enumerate(['base', 'specular', 'ldr']):
            im = Image.open(ROOT/'outputs'/name/'test_renders'/(stem+f'_{component}.png')).convert('RGB')
            im.thumbnail((cell, cell))
            sheet.paste(im, (j*cell, i*(cell+30)+30))
            draw.text((j*cell+8, i*(cell+30)+8), f'{mode}: {component} (clipped)', fill='black')
    sheet.save(out/'components_comparison.png')
    specs = [('留出 PSNR @500 (dB)', 'test_psnr_500', '.3f'), ('留出 PSNR @2000 (dB)', 'test_psnr_2000', '.3f'),
             ('留出 PSNR @2500 (dB)', 'test_psnr_2500', '.3f'), ('留出 PSNR @10000 (dB)', 'test_psnr_10000', '.3f'),
             ('留出 SSIM @10000', 'test_ssim_10000', '.5f'), ('训练 PSNR @10000 (dB)', 'train_psnr_10000', '.3f'),
             ('训练−留出 PSNR (dB)', 'train_test_gap', '.3f'), ('最终高斯数', 'gaussians', ',d'),
             ('高斯参数总数', 'gaussian_parameters', ',d'), ('解码器参数总数', 'decoder_parameters', ',d'),
             ('每高斯外观维数', 'appearance_dim', 'd'), ('峰值 allocated 显存 (GiB)', 'peak_memory_gib', '.3f'),
             ('训练速度 (ms/iter)', 'training_ms_per_iteration', '.3f'), ('推理 FPS', 'inference_fps', '.1f'),
             ('留出未截断 HDR P99', 'test_hdr_p99', '.4f'), ('留出未截断 HDR Max', 'test_hdr_max', '.4f'),
             ('留出残差平均强度', 'mean_test_specular', '.6f'),
             ('留出残差 / HDR 强度总和', 'specular_to_hdr_sum_ratio', '.6f'),
             ('轨迹 depth-warp L1', 'trajectory_warp_l1', '.6f'), ('轨迹平均有效像素', 'trajectory_mean_valid_pixels', '.0f')]
    table = ['| 指标 | A: SH3 + 16 | B: Latent32 | C: SH0 + 16 |', '|---|---:|---:|---:|']
    for label, key, fmt in specs:
        table.append('| '+label+' | '+' | '.join(format(r[key], fmt) for r in all_runs)+' |')
    (out/'metrics_table.md').write_text('\n'.join(table)+'\n')
    print('\n'.join(table))


if __name__ == '__main__':
    main()
