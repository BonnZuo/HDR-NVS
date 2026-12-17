"""Summarize the fixed-protocol pilot runs, with plots and visual comparisons."""
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/recurrent_logev_report'
NAMES = ['pilot_A_cnn', 'pilot_B_rec1_logev', 'pilot_C_rec3_logev']
LABELS = ['A: CNN', 'B: K=1 Log-EV', 'C: K=3 Log-EV']


def read_json(path):
    return json.loads(path.read_text())


def main():
    rows, logs, metrics = [], [], []
    for name in NAMES:
        log = [json.loads(line) for line in (ROOT/'outputs'/name/'train_metrics.jsonl').read_text().splitlines()]
        met = read_json(ROOT/'outputs'/name/'test_renders/metrics.json')
        last = log[-1]
        row = dict(name=name, psnr=met['mean_psnr_linear'], ssim=met['mean_ssim_linear'],
                   peak_memory_gib=last['peak_memory_gib'], training_seconds=last['training_seconds'],
                   ms_per_iter=1000*last['training_seconds']/last['step'], gaussians=last['gaussians'],
                   initial_loss=log[0]['total'], final_loss=last['total'],
                   monitored_iterations=last['step'], nonfinite_count=sum(r['nonfinite_count'] for r in log),
                   latent_grad_norm_range=[min(r['latent_grad_norm'] for r in log), max(r['latent_grad_norm'] for r in log)],
                   geometry_grad_norm_range=[min(r['geometry_grad_norm'] for r in log), max(r['geometry_grad_norm'] for r in log)])
        if 'delta_log_mean' in met['per_view'][0]:
            for region in ('nonsat', 'sat'):
                weights = np.array([r[region+'_values'] for r in met['per_view']])
                for kind in ('delta_log_mean', 'effective_ev_mean'):
                    values = np.array([r[region+'_'+kind] for r in met['per_view']])
                    row[region+'_'+kind+'_per_step'] = np.average(values, axis=0, weights=weights).tolist()
            row['nonsat_delta_log_mean'] = float(np.mean(row['nonsat_delta_log_mean_per_step']))
            row['worst_view_step_nonsat_delta_log_mean'] = max(max(r['nonsat_delta_log_mean']) for r in met['per_view'])
            row['hdr_step_max_across_views'] = np.max([r['hdr_step_max'] for r in met['per_view']], axis=0).tolist()
            row['monotonic_violations'] = sum(r['monotonic_violations'] for r in met['per_view'])
        rows.append(row)
        logs.append(log)
        metrics.append(met)
    a, b, c = rows
    summary = dict(runs=rows, c_minus_a_psnr=c['psnr']-a['psnr'], c_minus_a_ssim=c['ssim']-a['ssim'],
                   c_vs_a_time_percent=100*(c['ms_per_iter']/a['ms_per_iter']-1),
                   c_minus_a_memory_gib=c['peak_memory_gib']-a['peak_memory_gib'],
                   verdict='NO-GO' if c['psnr'] < a['psnr']-0.3 else 'REVIEW',
                   reason='C held-out PSNR falls more than 0.3 dB below A' if c['psnr'] < a['psnr']-0.3 else 'Inspect remaining criteria')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for label, log in zip(LABELS, logs):
        x = [r['step'] for r in log]
        axes[0, 0].plot(x, [r['total'] for r in log], label=label)
        axes[0, 1].plot(x, [r['hdr_max'] for r in log], label=label)
        axes[0, 2].plot(x, [r['latent_grad_norm'] for r in log], label=label)
    for ax, title in zip(axes[0], ['Training total loss', 'Training HDR maximum (sampled views)', 'Latent gradient norm']):
        ax.set(xlabel='Iteration', title=title)
        ax.set_yscale('log')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    colors = ['C0', 'C1', 'C2']
    for ax, key, title in [(axes[1, 0], 'psnr', 'Held-out linear LDR PSNR (dB)'),
                           (axes[1, 1], 'ms_per_iter', 'Training time (ms/iter)'),
                           (axes[1, 2], 'peak_memory_gib', 'Peak allocated CUDA memory (GiB)')]:
        values = [r[key] for r in rows]
        ax.bar(['A', 'B', 'C'], values, color=colors)
        ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value, f'{value:.3f}', ha='center', va='bottom')
        ax.set_ylim(0, max(values)*1.15)
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png', dpi=160)
    plt.close(fig)

    selected = sorted(enumerate(metrics[2]['per_view']), key=lambda x: x[1]['sat_values'], reverse=True)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    for index, metric in selected[:2]:
        stem = f'{index:04d}_'+re.sub(r'[^\w.-]', '_', Path(metric['view']).stem)
        path = ROOT/'outputs'/NAMES[2]/'test_renders'
        tiles = [(path/f'{stem}_target.png', 'Target LDR'),
                 (ROOT/'outputs'/NAMES[0]/'test_renders'/f'{stem}_ldr.png', 'A: LDR'),
                 (ROOT/'outputs'/NAMES[1]/'test_renders'/f'{stem}_ldr.png', 'B: LDR'),
                 (path/f'{stem}_ldr.png', 'C: LDR'),
                 (path/f'{stem}_base.png', 'C: base RGB'),
                 *[(path/f'{stem}_step{t}_tonemapped.png', f'C: step {t}, Reinhard') for t in (1, 2, 3)],
                 (path/f'{stem}_target.png', 'Target LDR'),
                 *[(path/f'{stem}_step{t}_ev.png', f'C: step {t}, raw delta EV') for t in (1, 2, 3)]]
        sheet = Image.new('RGB', (4*272, 3*300+90), '#20242b')
        draw = ImageDraw.Draw(sheet)
        for i, (imagepath, title) in enumerate(tiles):
            x, y = (i % 4)*272, (i//4)*300
            draw.text((x+8, y+5), title, fill='white', font=font)
            sheet.paste(Image.open(imagepath).convert('RGB').resize((256, 256)), (x+8, y+30))
        draw.text((8, 905), f'View {metric["view"]}; heatmap fixed scale: black=0, yellow=2 EV/step (RGB mean).', fill='white', font=font)
        draw.text((8, 930), 'Reinhard: I/(1+I), then sRGB. LDR/base previews: clamp then sRGB.', fill='white', font=small)
        draw.text((8, 952), 'Heatmaps show raw predicted increments; effective increments also multiply the progressive soft mask.', fill='white', font=small)
        sheet.save(OUT/f'progression_{Path(metric["view"]).stem}.png')
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        for t in (1, 2, 3):
            delta = np.load(path/f'{stem}_step{t}_delta_log.npy').mean(-1)/np.log(2)
            mask = np.load(path/f'{stem}_step{t}_mask.npy')
            for row, values in enumerate((delta, delta*mask)):
                im = axes[row, t-1].imshow(values, vmin=0, vmax=0.05, cmap='magma')
                axes[row, t-1].set_title(f'Step {t}: '+('raw EV' if row == 0 else 'effective EV'))
                axes[row, t-1].axis('off')
        fig.suptitle(f'{metric["view"]}: fixed 0 to 0.05 EV display range (clipped for visibility)')
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.02, label='EV stops; RGB channel mean')
        fig.savefig(OUT/f'ev_detail_{Path(metric["view"]).stem}.png', dpi=160)
        plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
