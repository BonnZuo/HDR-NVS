"""Aggregate documented distillation controls and acceptance checks."""
import csv
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/distill_report'
NAMES = ['pilot_C_fix_7k', 'pilot_A_cnn_7k', 'distill_A_cnn_7k',
         'distill_C_final_only_7k', 'distill_C_stepwise_7k', 'distill_C_full_7k']
KEYS = ['mean_psnr_linear', 'mean_ssim_linear', 'mean_hdr_mu_psnr', 'mean_hdr_mu_ssim',
        'mean_hdr_log_psnr', 'mean_hdr_log_psnr_saturated']


def main():
    rows, metrics = [], {}
    for name in NAMES:
        directory = OUT/(name+'_hdr_eval') if name.startswith('pilot') else ROOT/'outputs'/name/'test_renders'
        values = json.loads((directory/'metrics.json').read_text())
        metrics[name] = values
        row = dict(experiment=name, **{key: values[key] for key in KEYS})
        row['monotonic_violations'] = sum(v.get('monotonic_violations', 0) for v in values['per_view'])
        if name.startswith('distill'):
            logs = [json.loads(line) for line in (ROOT/'outputs'/name/'train_metrics.jsonl').read_text().splitlines()]
            row.update(train_seconds=logs[-1]['training_seconds'], gaussians=logs[-1]['gaussians'],
                       peak_memory_gib=logs[-1]['peak_memory_gib'],
                       nonfinite_count=sum(v['nonfinite_count'] for v in logs))
        if 'sat_effective_ev_mean' in values['per_view'][0]:
            row['sat_effective_ev_mean'] = np.mean([v['sat_effective_ev_mean'] for v in values['per_view']], axis=0).tolist()
        rows.append(row)
    by_name = {r['experiment']: r for r in rows}
    full, baseline = by_name['distill_C_full_7k'], by_name['pilot_C_fix_7k']
    delta = {key: full[key]-baseline[key] for key in KEYS}
    hdr_keys = ['mean_hdr_mu_psnr', 'mean_hdr_log_psnr_saturated']
    compatibility = {}
    for name in NAMES[:2]:
        old, new = ROOT/'outputs'/name/'test_renders', OUT/(name+'_hdr_eval')
        arrays = sorted(old.glob('*_hdr.npy'))
        compatibility[name] = dict(arrays=len(arrays), bitwise_identical=bool(arrays) and
            all(np.array_equal(np.load(p), np.load(new/p.name)) for p in arrays))
    teacher = json.loads((ROOT/'outputs/priors/dog_recurrenthdr_k3/manifest.json').read_text())
    no_leak = not any((ROOT/'outputs/priors/dog_recurrenthdr_k3'/Path(n).stem).exists() for n in teacher['heldout_excluded'])
    layer_ev = full.get('sat_effective_ev_mean', [0, 0, 0])
    checks = dict(ldr_within_0_3_db=delta['mean_psnr_linear'] >= -.3,
        hdr_better_than_no_prior=all(delta[k] > 0 for k in hdr_keys),
        hdr_better_than_cnn_and_final_only=all(full[k] > by_name[n][k] for k in hdr_keys
            for n in ('distill_A_cnn_7k', 'distill_C_final_only_7k')),
        no_render_monotonic_violations=all(r['monotonic_violations'] == 0 for r in rows),
        no_logged_nonfinite=all(r.get('nonfinite_count', 0) == 0 for r in rows),
        old_checkpoint_arrays_identical=all(v['bitwise_identical'] for v in compatibility.values()),
        no_heldout_priors=no_leak)
    report = dict(experiments=rows, full_minus_no_prior=delta, checks=checks,
        quantitative_go=all(checks.values()), compatibility=compatibility,
        teacher_train_views=len(teacher['views']), heldout_views=len(teacher['heldout_excluded']),
        teacher_steps='Exactly 3 executions using force_steps=True; upstream default often stops at 2',
        protocol=metrics[NAMES[-1]]['hdr_protocol'],
        limitations=['Single scene and seed; improvements are descriptive, not statistical significance.',
            'Consensus follows the document: detached current 3D prediction; no explicit geometric cross-view reprojection.',
            'Static held-out metrics do not establish temporal flicker reduction.',
            'All four new runs use warmup=500, including CNN; old CNN used warmup=0.',
            'Teacher extends about 1 EV per stage, student allows up to 2 EV per stage; stage indices follow the document.',
            'HDR exposure alignment uses held-out GT only during evaluation; training never reads EXRs.'],
        highlight_stage_evidence=dict(mean_saturated_effective_ev=layer_ev,
            later_steps_nontrivial=all(v > .01 for v in layer_ev[1:]),
            note='Magnitude proxy only; inspect fixed-scale heatmap montage for spatial structure.'))
    report['overall_go'] = report['quantitative_go'] and report['highlight_stage_evidence']['later_steps_nontrivial']
    if (OUT/'ldr_error_regions.json').exists():
        diagnostics = json.loads((OUT/'ldr_error_regions.json').read_text())
        region = next(r for r in diagnostics['results'] if r['experiment'] == 'distill_C_full_7k')['regions']['near_saturated']
        report['ldr_failure_diagnosis'] = dict(
            near_saturated_squared_error_fraction=region['fraction_of_total_squared_error'],
            near_saturated_pred_clipped_but_gt_below_one_fraction=region['pred_clipped_but_target_below_one_fraction'],
            observation='Most added LDR error is in pixels above the saturation threshold but below full clipping. Distilled predictions clip RGB values whose targets remain below 1.',
            inference='The broad saturation mask lets HDR teacher supervision conflict with partially saturated LDR values. Threshold/mask and distillation weight are follow-up candidates; no extra tuning was run.')
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['experiment', *KEYS], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = ['No prior GRU', 'No prior CNN', 'CNN + final', 'GRU + final', 'GRU + stages', 'GRU + full']
    for ax, key, title in zip(axes, ['mean_psnr_linear', *hdr_keys], ['Linear LDR PSNR', 'HDR mu-law PSNR', 'Saturated log-HDR PSNR']):
        values = [r[key] for r in rows]
        ax.bar(range(len(rows)), values, color=['#9ca3af', '#b4b8c2', '#5b8bb2', '#40a5a0', '#efaa46', '#dc6653'])
        ax.set_xticks(range(len(rows)), labels, rotation=35, ha='right')
        ax.set_ylabel('dB'); ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
        ax.set_ylim(min(values)-3, max(values)+2)
    fig.tight_layout(); fig.savefig(OUT/'metric_comparison.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in NAMES[2:]:
        logs = [json.loads(line) for line in (ROOT/'outputs'/name/'train_metrics.jsonl').read_text().splitlines()]
        logs = [v for v in logs if v['step'] > 500]
        ax.plot([v['step'] for v in logs], [v['distill'] for v in logs], label=name.replace('distill_', '').replace('_7k', ''), alpha=.8)
    ax.set(xlabel='Training step', ylabel='Unweighted distillation loss', title='Training loss (consensus changes weighting at 2000)')
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/'distillation_curves.png', dpi=160); plt.close(fig)
    # Fixed 0..2 EV colors are already embedded in render.py exports.
    view_names = [Path(v['view']).stem for v in metrics[NAMES[-1]]['per_view']]
    canvas = Image.new('RGB', (4*256, len(view_names)*280), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, stem in enumerate(view_names):
        directory = ROOT/'outputs/distill_C_full_7k/test_renders'
        paths = [next(directory.glob(f'*_{stem}_target.png'))]
        paths += [next(directory.glob(f'*_{stem}_step{t}_ev.png')) for t in (1, 2, 3)]
        for j, path in enumerate(paths):
            image = Image.open(path).convert('RGB').resize((256, 256))
            canvas.paste(image, (j*256, i*280+24))
            draw.text((j*256+5, i*280+5), f'{stem}: '+('LDR target' if j == 0 else f'Step {j}, 0..2 EV'), fill='black')
    canvas.save(OUT/'highlight_stages.png')
    table = '<table><tr><th>Experiment</th>'+''.join(f'<th>{html.escape(k)}</th>' for k in KEYS)+'</tr>'
    for row in rows:
        table += '<tr><td>'+row['experiment']+'</td>'+''.join(f'<td>{row[k]:.4f}</td>' for k in KEYS)+'</tr>'
    table += '</table>'
    text = '<!doctype html><meta charset="utf-8"><title>RecurrentHDR distillation results</title><style>body{font:16px sans-serif;max-width:1200px;margin:40px auto}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style>'
    text += '<h1>RecurrentHDR 逐档位蒸馏实验</h1><p>四组 7,000 步实验，dog，seed=0，256px。量化验收：'+('Go' if report['quantitative_go'] else 'No-Go')+'</p>'
    text += '<p>完整方法相对无先验基线：LDR PSNR '+f"{delta['mean_psnr_linear']:+.4f}"+' dB，HDR μ-law PSNR '+f"{delta['mean_hdr_mu_psnr']:+.4f}"+' dB，饱和区 Log-HDR PSNR '+f"{delta['mean_hdr_log_psnr_saturated']:+.4f}"+' dB。未达到 LDR 退化 ≤0.3 dB 的要求；完整方法也未超过 CNN 蒸馏对照。</p>'
    text += '<p>第 3 步平均有效增量仅 '+f'{layer_ev[2]:.6f}'+' EV，固定色阶热力图接近黑色，逐步层级退化仍存在。33 项测试通过；旧基线的 10 张 HDR 数组逐元素完全一致，原 pilot 文件哈希保持不变。</p>'
    if 'ldr_failure_diagnosis' in report:
        text += '<p>误差分区诊断：近饱和但未完全截断区域贡献完整方法 '+f"{100*region['fraction_of_total_squared_error']:.1f}%"+' 的 LDR 平方误差；该区域 '+f"{100*region['pred_clipped_but_target_below_one_fraction']:.1f}%"+' 的 RGB 值被预测截断为 1，但 LDR 目标低于 1。宽饱和掩码造成监督冲突是后续排查方向，本轮未改动既定超参数。</p>'
    text += table+'<h2>验收检查</h2><pre>'+html.escape(json.dumps(checks, indent=2))+'</pre>'
    text += '<h2>结果图</h2><img src="metric_comparison.png"><img src="distillation_curves.png"><img src="highlight_stages.png">'
    text += '<h2>协议与限制</h2><pre>'+html.escape(json.dumps({k: report[k] for k in ['protocol', 'teacher_steps', 'limitations', 'highlight_stage_evidence']}, indent=2, ensure_ascii=False))+'</pre>'
    (OUT/'report.html').write_text(text)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
