"""Compare old pilots with the three mask/warmup follow-up experiments."""
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/recurrent_fix_report'
NAMES = ['pilot_A_cnn', 'pilot_C_rec3_logev', 'pilot_C_fix_3k', 'pilot_A_cnn_7k', 'pilot_C_fix_7k']
LABELS = ['CNN 3k', 'Original C 3k', 'Fixed C 3k', 'CNN 7k', 'Fixed C 7k']


def main():
    rows, logs, renders = [], [], []
    for name in NAMES:
        path = ROOT/'outputs'/name
        log = [json.loads(s) for s in (path/'train_metrics.jsonl').read_text().splitlines()]
        metrics = json.loads((path/'test_renders/metrics.json').read_text())
        last = log[-1]
        assert metrics['views'] == 5
        row = dict(name=name, iterations=last['step'], psnr=metrics['mean_psnr_linear'],
                   ssim=metrics['mean_ssim_linear'], training_seconds=last['training_seconds'],
                   ms_per_iter=last['training_seconds']*1000/last['step'],
                   peak_memory_gib=last['peak_memory_gib'], final_gaussians=last['gaussians'],
                   nonfinite_count=sum(r['nonfinite_count'] for r in log))
        if 'nonsat_delta_log_mean' in metrics['per_view'][0]:
            weights = np.array([r['nonsat_values'] for r in metrics['per_view']])
            row['nonsat_delta_log_per_step'] = np.average(
                [r['nonsat_delta_log_mean'] for r in metrics['per_view']], axis=0, weights=weights).tolist()
            row['nonsat_delta_log_mean'] = float(np.mean(row['nonsat_delta_log_per_step']))
            row['nonsat_effective_ev_per_step'] = np.average(
                [r['nonsat_effective_ev_mean'] for r in metrics['per_view']], axis=0, weights=weights).tolist()
            row['nonsat_effective_ev_total'] = float(np.sum(row['nonsat_effective_ev_per_step']))
            row['monotonic_violations'] = sum(r['monotonic_violations'] for r in metrics['per_view'])
        if name.startswith('pilot_C_fix'):
            warm = [r for r in log if r['step'] <= 500]
            assert warm and all(r['decoder_warmup'] and r['latent_grad_norm'] == 0 for r in warm)
            assert all('regularization' not in r and 'delta_log_mean' not in r for r in warm)
            first_joint = next(r for r in log if r['step'] == 501)
            assert first_joint['latent_grad_norm'] > 0 and 'regularization' in first_joint
            row['warmup_logged_steps_verified'] = len(warm)
            row['step_501_latent_grad_norm'] = first_joint['latent_grad_norm']
        rows.append(row)
        logs.append(log)
        renders.append(metrics)
    a3, old, c3, a7, c7 = rows
    summary = dict(runs=rows, fix3k_minus_cnn3k_psnr=c3['psnr']-a3['psnr'],
                   fix3k_within_0_3db=c3['psnr'] >= a3['psnr']-.3,
                   fix3k_minus_original_c_psnr=c3['psnr']-old['psnr'],
                   fix7k_minus_cnn7k_psnr=c7['psnr']-a7['psnr'],
                   fix7k_minus_cnn3k_psnr=c7['psnr']-a3['psnr'])
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    table = '| 实验 | 线性 LDR PSNR / dB | SSIM | 未饱和区平均 Δe | 训练时间 / s | 峰值显存 / GiB |\n'
    table += '| --- | ---: | ---: | ---: | ---: | ---: |\n'
    for row in rows:
        delta = f"{row['nonsat_delta_log_mean']:.8f}" if 'nonsat_delta_log_mean' in row else 'N/A'
        table += f"| `{row['name']}` | {row['psnr']:.4f} | {row['ssim']:.6f} | {delta} | {row['training_seconds']:.3f} | {row['peak_memory_gib']:.4f} |\n"
    (OUT/'comparison_table.md').write_text(table)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = ['C0', 'C1', 'C2', 'C0', 'C3']
    positions = np.arange(len(rows))
    axes[0].bar(positions, [r['psnr'] for r in rows], color=colors)
    axes[0].axhline(a3['psnr']-.3, color='grey', ls='--', label='CNN 3k - 0.3 dB')
    axes[0].set(title='Held-out linear LDR PSNR', ylabel='dB', ylim=(min(r['psnr'] for r in rows)-.4, max(r['psnr'] for r in rows)+.4))
    axes[0].set_xticks(positions, LABELS, rotation=25, ha='right')
    axes[0].legend(fontsize=8)
    for label, log in zip(LABELS, logs):
        axes[1].plot([r['step'] for r in log], [r['total'] for r in log], label=label, lw=1)
    axes[1].set(title='Training total loss (sampled views)', xlabel='Iteration', yscale='log')
    axes[1].axvline(500, color='grey', ls=':', lw=1)
    axes[1].legend(fontsize=7)
    for i, row in enumerate(rows):
        if 'nonsat_effective_ev_total' in row:
            axes[2].bar(i, row['nonsat_effective_ev_total'], color=colors[i])
    axes[2].set(title='Nonsaturated effective EV, summed steps', ylabel='Mean EV stops', yscale='log')
    axes[2].set_xticks(positions, LABELS, rotation=25, ha='right')
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png', dpi=160)
    plt.close(fig)

    # Fixed display range for the same view across all three recurrent variants.
    view = '0_3.png'
    index = next(i for i, r in enumerate(renders[1]['per_view']) if r['view'] == view)
    stem = f'{index:04d}_'+re.sub(r'[^\w.-]', '_', Path(view).stem)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for column, row_index in enumerate((1, 2, 4)):
        path = ROOT/'outputs'/NAMES[row_index]/'test_renders'
        axes[0, column].imshow(plt.imread(path/f'{stem}_ldr.png'))
        axes[0, column].set_title(LABELS[row_index]+': LDR')
        effective = np.zeros((256, 256))
        for step in (1, 2, 3):
            delta = np.load(path/f'{stem}_step{step}_delta_log.npy').mean(-1)
            mask = np.load(path/f'{stem}_step{step}_mask.npy')
            effective += delta*mask/math.log(2)
        im = axes[1, column].imshow(effective, vmin=0, vmax=.05, cmap='magma')
        axes[1, column].set_title('Total effective EV (0 to 0.05)')
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle('Same held-out view: 0_3.png; heatmap clipping only affects display')
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.02, label='EV stops; RGB channel mean')
    fig.savefig(OUT/'edge_response_comparison.png', dpi=160)
    plt.close(fig)
    print(table)
    print(json.dumps({k: v for k, v in summary.items() if k != 'runs'}, indent=2))


if __name__ == '__main__':
    main()
