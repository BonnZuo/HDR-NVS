"""Aggregate LREE controls, effective-stop distributions, and compatibility audits."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hdr_nvs.data import SceneDataset, srgb_to_linear
from hdr_nvs.metrics import load_hdr_reference
from run_lree_1ev import digest, GROUPS, ROOT, OUT, OLD
from summarize_twostage_7k import equal

LABELS = dict(zip(GROUPS, ('E1', 'E2', 'E3')))
SCENES = ('chair_exp4', 'bear_exp4')


def load_json(path):
    return json.loads(path.read_text())


def freeze_audit(directory):
    states = {step: torch.load(directory/f'checkpoint_{step:06d}.pt', map_location='cpu', weights_only=False)
              for step in (8500, 8501, 10000)}
    first = states[8500]
    fg = first['gaussians']
    assert not first['decoder_optimizer']['state']
    assert fg['state_dict']['_specular_latents'].count_nonzero() == 0
    result = {}
    for step in (8501, 10000):
        last = states[step]
        lg = last['gaussians']
        assert all(equal(value, lg['state_dict'][key]) for key, value in fg['state_dict'].items()
                   if key != '_specular_latents')
        assert fg['active_sh_degree'] == lg['active_sh_degree'] == 3
        assert not torch.equal(fg['state_dict']['_specular_latents'], lg['state_dict']['_specular_latents'])
        assert any(not torch.equal(value, last['decoder'][key]) for key, value in first['decoder'].items())
        for group in fg['optimizer']['param_groups']:
            if group['name'] == 'specular_latents':
                assert group['params'][0] not in fg['optimizer']['state']
                continue
            other = next(g for g in lg['optimizer']['param_groups'] if g['name'] == group['name'])
            assert equal(group, other)
            for pid in group['params']:
                assert equal(fg['optimizer']['state'][pid], lg['optimizer']['state'][pid])
        result[str(step)] = dict(base_parameters_buffers_adam_exact=True, latent_decoder_updated=True)
        if last['decoder_config']['architecture'] == 'lree_1ev':
            for prefix in ('encoder.', 'decoder.'):
                assert any(not torch.equal(value, last['decoder'][key])
                           for key, value in first['decoder'].items() if key.startswith(prefix))
            result[str(step)]['encoder_updated'] = True
    logs = [json.loads(line) for line in (directory/'train_metrics.jsonl').read_text().splitlines()]
    assert logs[-1]['step'] == 10000
    assert all(r['nonfinite_count'] == 0 for r in logs)
    for r in logs:
        if r['step'] <= 8500:
            assert r['distill'] == r['latent_grad_norm'] == r['decoder_grad_norm'] == 0
            assert not r['base_frozen'] and r['decoder_warmup']
        else:
            assert r['base_frozen'] and r['geometry_grad_norm'] == 0
            factor = .1**((r['step']-8500)/1500)
            assert np.isclose(r['latent_lr'], .01*factor, rtol=1e-12)
            assert np.isclose(r['decoder_lr'], .001*factor, rtol=1e-12)
    activated = next(r for r in logs if r['step'] == 8501)
    assert activated['latent_grad_norm'] > 0 and activated['decoder_grad_norm'] > 0
    result['zero_gradient_logged_steps'] = {
        key: [r['step'] for r in logs if r['step'] > 8500 and r[key] == 0]
        for key in ('latent_grad_norm', 'decoder_grad_norm')}
    return result, logs[-1]


def summarize_render(scene, directory, group, phase):
    metrics = load_json(directory/'metrics.json')
    assert metrics['views'] == 5
    threshold = float(srgb_to_linear(torch.tensor(.95)))
    errors, count, maxima = 0., 0, []
    buckets, mask_buckets = {}, {}
    for view in scene.test:
        stem = Path(view.camera.name).stem
        hdr = np.load(next(directory.glob(f'*_{stem}_hdr.npy')))
        base = np.load(next(directory.glob(f'*_{stem}_base.npy')))
        assert np.isfinite(hdr).all() and np.isfinite(base).all()
        maxima.append(float(base.max()))
        target = scene.target(view, 'cpu')[0].permute(1, 2, 0).numpy()
        maximum = target.max(-1, keepdims=True)
        near = np.broadcast_to((maximum > threshold) & (maximum < .999), target.shape)
        errors += float(np.square(np.clip(hdr, 0, 1)-target)[near].astype(np.float64).sum())
        count += int(near.sum())
        saturated = np.broadcast_to(maximum > threshold, target.shape)
        previous = base if group != 'convgru_baseline' else np.maximum(base, 1e-4)
        n = len(metrics['per_view'][0].get('delta_log_mean', []))
        for step in range(1, n+1):
            delta = np.load(next(directory.glob(f'*_{stem}_step{step}_delta_log.npy')))
            mask = np.load(next(directory.glob(f'*_{stem}_step{step}_mask.npy')))
            if mask.ndim == 2:
                mask = np.broadcast_to(mask[..., None], delta.shape)
            effective = delta*mask/np.log(2)
            assert np.isfinite(effective).all() and (effective >= 0).all()
            bound = 2 if group == 'convgru_baseline' else 1
            assert effective.max() <= bound+1e-5
            for region_name, region in (('all', np.ones_like(saturated)), ('sat', saturated), ('nonsat', ~saturated)):
                buckets.setdefault((step, region_name), []).append(effective[region].astype(np.float64))
                mask_buckets.setdefault((step, region_name), []).append(mask[region].astype(np.float64))
    distributions = []
    for (step, region), arrays in buckets.items():
        values = np.concatenate(arrays)
        masks = np.concatenate(mask_buckets[(step, region)])
        q = np.quantile(values, [0, .25, .5, .75, .9, .95, .99, 1])
        distributions.append(dict(step=step, region=region, values=len(values), mean=float(values.mean()),
            std=float(values.std()), **dict(zip(('min', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'max'), map(float, q))),
            fraction_gt_1e_4=float((values > 1e-4).mean()), mask_mean=float(masks.mean()),
            mask_fraction_gt_half=float((masks > .5).mean())))
    assert all(v.get('monotonic_violations', 0) == 0 for v in metrics['per_view'])
    keys = ('mean_psnr_linear', 'mean_ssim_linear', 'mean_hdr_mu_psnr',
            'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated')
    summary = {key: metrics[key] for key in keys}
    summary.update(near_saturated_mse=errors/max(count, 1), mean_base_max=float(np.mean(maxima)),
                   inference_benchmark=metrics['inference_benchmark'],
                   effective_ev_view_equal_mean=(np.mean([v['sat_effective_ev_mean'] for v in metrics['per_view']], axis=0).tolist()
                                                if buckets else []),
                   directory=str(directory.relative_to(ROOT)))
    return summary, distributions


def main():
    selected = {s['name']: s for s in load_json(OLD/'selected_scenes.json')}
    rows, extrapolation, audits, compatibility, prior_audits, distributions = [], [], {}, {}, {}, []
    for name in SCENES:
        selection = selected[name]
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0, initial_points=5000)
        prior = OLD/'priors'/name
        pm = load_json(prior/'manifest.json')
        assert set(pm['views']) == {v.camera.name for v in scene.train}
        assert not any((prior/Path(v.camera.name).stem).exists() for v in scene.test)
        prior_audits[name] = dict(training_views=len(scene.train), test_views=len(scene.test), heldout_priors_absent=True)
        original = ROOT/'outputs'/f'overexp_{name}_baseline_7k/test_renders'
        rerender = OUT/'legacy_rerender'/name
        identical = {p.name: np.array_equal(np.load(p), np.load(rerender/p.name)) for p in original.glob('*.npy')}
        assert identical and all(identical.values())
        compatibility[name] = dict(arrays=len(identical), all_bitwise_identical=True)
        for group in GROUPS:
            directory = ROOT/'outputs/lree_1ev_10k'/name/group
            audit, training = freeze_audit(directory)
            audits[name+'/'+group] = audit
            first, _ = summarize_render(scene, directory/'stage1_renders', group, 'stage1')
            final, dist = summarize_render(scene, directory/'test_renders', group, 'K3')
            row = dict(scene=name, group=group, label=LABELS[group], **final,
                stage1_psnr=first['mean_psnr_linear'], stage1_ssim=first['mean_ssim_linear'],
                stage2_psnr_degradation=first['mean_psnr_linear']-final['mean_psnr_linear'],
                stage2_ssim_degradation=first['mean_ssim_linear']-final['mean_ssim_linear'],
                training_seconds=training['training_seconds'], peak_memory_gib=training['peak_memory_gib'],
                final_points=training['gaussians'])
            rows.append(row)
            distributions += [dict(scene=name, group=group, phase='K3', **d) for d in dist]
            if group == 'lree_1ev_prog':
                extra, dist4 = summarize_render(scene, directory/'infer4_renders', group, 'K4')
                delta = {key: extra[key]-final[key] for key in
                    ('mean_psnr_linear', 'mean_hdr_mu_psnr', 'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated')}
                extrapolation.append(dict(scene=name, **extra, delta_from_k3=delta))
                distributions += [dict(scene=name, group=group, phase='K4', **d) for d in dist4]
                for p in (directory/'test_renders').glob('*_step[123]_*.npy'):
                    assert np.array_equal(np.load(p), np.load(directory/'infer4_renders'/p.name))
    for row in rows:
        baseline = next(r for r in rows if r['scene'] == row['scene'] and r['label'] == 'E1')
        row['versus_e1'] = {key: row[key]-baseline[key] for key in
                           ('mean_psnr_linear', 'mean_hdr_mu_psnr', 'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated')}
    inventory = load_json(OUT/'original_artifact_inventory.json')
    for path, info in inventory.items():
        stat = (ROOT/path).stat()
        assert info == dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns), path
    reused = load_json(OUT/'reused_artifact_hashes.json')
    assert all(digest(ROOT/p) == h for p, h in reused.items())
    manifest = load_json(OUT/'manifest.json')
    assert all(digest(ROOT/p) == h for p, h in manifest['source_sha256'].items())
    report = dict(date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(), rows=rows,
        extrapolation=extrapolation, ev_distributions=distributions, freeze_audits=audits,
        legacy_compatibility=compatibility, prior_audits=prior_audits,
        original_artifacts_stat_unchanged=len(inventory), reused_artifacts_sha256_unchanged=len(reused),
        unit_tests=manifest['unit_tests'], source_hashes_unchanged=True)
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as stream:
        fields = ['scene', 'label', 'group', 'stage1_psnr', 'stage1_ssim', 'mean_psnr_linear', 'mean_ssim_linear',
                  'stage2_psnr_degradation', 'stage2_ssim_degradation', 'mean_hdr_mu_psnr', 'mean_hdr_mu_ssim',
                  'mean_hdr_log_psnr_saturated', 'near_saturated_mse', 'training_seconds', 'peak_memory_gib', 'final_points']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    with (OUT/'ev_distributions.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(distributions[0]))
        writer.writeheader()
        writer.writerows(distributions)
    figures(report, selected)
    write_report(report)
    print(json.dumps({key: value for key, value in report.items() if key not in ('ev_distributions', 'freeze_audits')}, indent=2))


def figures(report, selections):
    rows = report['rows']
    colors = ('#6484b5', '#d4a04f', '#3a9f8e')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for i, name in enumerate(SCENES):
        subset = [r for r in rows if r['scene'] == name]
        for ax, key, title in zip(axes[i], ('mean_psnr_linear', 'mean_hdr_mu_psnr', 'mean_hdr_log_psnr_saturated'),
                                  ('Linear LDR PSNR', 'HDR mu-law PSNR', 'Saturated log-HDR PSNR')):
            values = [r[key] for r in subset]
            ax.bar(['E1', 'E2', 'E3'], values, color=colors)
            ax.set_title(name+' / '+title)
            ax.set_ylabel('dB')
            ax.set_ylim(min(values)-.6, max(values)+.5)
            for j, value in enumerate(values):
                ax.text(j, value+.02, f'{value:.3f}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT/'metric_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, SCENES):
        for color, group in zip(colors, GROUPS):
            data = [d for d in report['ev_distributions'] if d['scene'] == name and d['group'] == group
                    and d['phase'] == 'K3' and d['region'] == 'sat']
            ax.plot([d['step'] for d in data], [d['mean'] for d in data], 'o-', label=LABELS[group], color=color)
        extra = next(r for r in report['extrapolation'] if r['scene'] == name)
        ax.scatter([4], [extra['effective_ev_view_equal_mean'][3]], marker='x', color=colors[-1], label='E3 K4')
        ax.set_yscale('symlog', linthresh=1e-7)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_title(name)
        ax.set_xlabel('Step')
        ax.set_ylabel('Effective EV / saturated RGB elements')
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'effective_ev.png', dpi=160)
    plt.close(fig)
    canvas = Image.new('RGB', (6*256, 2*292), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(SCENES):
        selection = selections[name]
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0)
        chosen = max((v for v in selection['selection']['per_view'] if v['split'] == 'test'), key=lambda v: v['pixel_any_fraction'])
        obs = next(v for v in scene.test if v.camera.name == chosen['view'])
        stem = Path(obs.camera.name).stem
        subset = [r for r in rows if r['scene'] == name]
        baseline = ROOT/subset[0]['directory']
        metrics = load_json(baseline/'metrics.json')
        peak = next(v for v in metrics['per_view'] if v['view'] == chosen['view'])['hdr_gt_p99']
        def tone(array):
            return Image.fromarray((np.log1p(5000*np.clip(array/peak, 0, 1))/np.log1p(5000)*255).round().astype('uint8'))
        ref = load_hdr_reference(Path(selection['bound_source'])/'exr', chosen['view'],
                                 (obs.camera.height, obs.camera.width), 'cpu')[0].permute(1, 2, 0).numpy()
        images = [Image.open(next(baseline.glob(f'*_{stem}_target.png'))), tone(ref)]
        titles = [name+' '+chosen['view'], 'GT mu-law / shared P99']
        extra = next(r for r in report['extrapolation'] if r['scene'] == name)
        for row, label in [(r, r['label']) for r in subset]+[(extra, 'E3 K4')]:
            directory = ROOT/row['directory']
            metrics = load_json(directory/'metrics.json')
            view = next(v for v in metrics['per_view'] if v['view'] == chosen['view'])
            images.append(tone(np.load(next(directory.glob(f'*_{stem}_hdr.npy')))*view['hdr_alignment_scale']))
            titles.append(label+f" mu PSNR {view['hdr_mu_psnr']:.3f}")
        for j, (im, title) in enumerate(zip(images, titles)):
            draw.text((j*256+4, i*292+5), title, fill='black')
            canvas.paste(im.resize((256, 256)), (j*256, i*292+28))
    canvas.save(OUT/'heldout_hdr_comparison.png')


def write_report(report):
    rows = report['rows']
    lines = [f"# LREE +1 EV 闭环实验结果\n\n实验日期：{report['date']}。两个场景各三组、每组从头训练 10,000 步，30 训练/5 留出视角，seed=0。",
        '## 主要结论\n']
    for name in SCENES:
        e3 = next(r for r in rows if r['scene'] == name and r['label'] == 'E3')
        extra = next(r for r in report['extrapolation'] if r['scene'] == name)
        d = e3['versus_e1']
        lines.append(f"- {name}：E3 相对 E1 的 HDR μ PSNR {d['mean_hdr_mu_psnr']:+.4f} dB、饱和区 Log PSNR {d['mean_hdr_log_psnr_saturated']:+.4f} dB；Stage 2 追加 LDR 退化 {e3['stage2_psnr_degradation']:+.4f} dB；外推第四步有效 EV 均值 {extra['effective_ev_view_equal_mean'][3]:.3e}。")
    lines += ['\n单种子、两个场景的结果仅为描述性对照。架构初始化消耗的随机数及 CUDA 增密/归约会使 Stage 1 基础模型略有差异；不将微小指标差异解释为稳定优势。',
        '## 主要指标\n',
        '| 场景 | 组 | 8500 LDR PSNR | 8500 SSIM | 10000 LDR PSNR | 10000 SSIM | Stage 2 退化 dB | SSIM 下降 | HDR μ PSNR | HDR μ SSIM | 饱和 Log PSNR | 近饱和 MSE |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['scene']} | {r['label']} | {r['stage1_psnr']:.4f} | {r['stage1_ssim']:.6f} | {r['mean_psnr_linear']:.4f} | {r['mean_ssim_linear']:.6f} | {r['stage2_psnr_degradation']:+.4f} | {r['stage2_ssim_degradation']:+.6f} | {r['mean_hdr_mu_psnr']:.4f} | {r['mean_hdr_mu_ssim']:.6f} | {r['mean_hdr_log_psnr_saturated']:.4f} | {r['near_saturated_mse']:.8f} |")
    lines += ['\n退化定义为同组 8500 步指标减去 10000 步指标，负数表示改善。',
        '\n![指标比较](outputs/lree_1ev_report/metric_comparison.png)',
        '\n![统一曝光下的留出视角 HDR](outputs/lree_1ev_report/heldout_hdr_comparison.png)',
        '\n## 各步有效 EV 分布\n',
        '以下使用既有评测饱和像素区域，选择区域内全部 RGB 元素，统计 `delta_g × mask / ln(2)`。均值与分位数汇总五视角全部元素；完整 all/sat/nonsat 分布及各步 mask 统计见 CSV。',
        '\n| 场景 | 组 | K | 步 | 均值 EV | P50 | P95 | P99 | 最大 EV | EV>1e-4 比例 | mask 均值 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for d in report['ev_distributions']:
        if d['region'] != 'sat' or (d['phase'] == 'K4' and d['step'] != 4):
            continue
        lines.append(f"| {d['scene']} | {LABELS[d['group']]} | {d['phase'][1:]} | {d['step']} | {d['mean']:.3e} | {d['p50']:.3e} | {d['p95']:.3e} | {d['p99']:.3e} | {d['max']:.6f} | {d['fraction_gt_1e_4']:.4%} | {d['mask_mean']:.3e} |")
    lines += ['\n![有效 EV](outputs/lree_1ev_report/effective_ev.png)',
        '\n按给定公式严格实施 `I_norm^(k)=I^(k)/2^k`，即使某步实际未达到 +1 EV 也固定降一档。若实际增益不足，后续归一化值会持续降低，软掩码与有效增益随之减小。该现象可用上表的后续步 mask/EV 直接检验，不能仅凭共享权重就认定曝光外推有效。对于基础图中已经超过 1 的像素，固定除以 2^k 也不保证严格落入 [0,1]；实现没有额外 clamp 改动方案。',
        '\n## E3 外推 K=4\n',
        '| 场景 | K=3 μ PSNR | K=4 μ PSNR | Δ μ PSNR | K=3 饱和 Log PSNR | K=4 饱和 Log PSNR | Δ Log PSNR | 第四步 EV 均值 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for extra in report['extrapolation']:
        r = next(r for r in rows if r['scene'] == extra['scene'] and r['label'] == 'E3')
        lines.append(f"| {r['scene']} | {r['mean_hdr_mu_psnr']:.6f} | {extra['mean_hdr_mu_psnr']:.6f} | {extra['delta_from_k3']['mean_hdr_mu_psnr']:+.6f} | {r['mean_hdr_log_psnr_saturated']:.6f} | {extra['mean_hdr_log_psnr_saturated']:.6f} | {extra['delta_from_k3']['mean_hdr_log_psnr_saturated']:+.6f} | {extra['effective_ev_view_equal_mean'][3]:.3e} |")
    lines += ['\nK=4 复用 K=3 权重，无额外训练；已核查前三步导出数组逐元素完全相同。第四步均值先按视角再等权平均。',
        '\n## 开销\n',
        '| 场景 | 组 | 训练秒数 | 训练峰值 allocated GiB | K=3 推理 FPS | 推理峰值 allocated GiB | 最终点数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        b = r['inference_benchmark']
        lines.append(f"| {r['scene']} | {r['label']} | {r['training_seconds']:.2f} | {r['peak_memory_gib']:.4f} | {b['fps']:.2f} | {b['peak_allocated_gib']:.4f} | {r['final_points']} |")
    for r in report['extrapolation']:
        lines.append(f"\n{r['scene']} E3 K=4：{r['inference_benchmark']['fps']:.2f} FPS；峰值 allocated {r['inference_benchmark']['peak_allocated_gib']:.4f} GiB。")
    lines += ['\nRTX 4090，batch=1，256px。训练时间扣除 checkpoint 写盘，不含数据加载和单独评测，包含逐步有限性/单调性检查；GPU 训练日志的最终读数可能存在最后一次异步提交的轻微误差。推理按视角预热 3 次、同步后测量 20 次完整 rasterization+decoder，排除文件导出、指标计算及数据加载；显存为 PyTorch allocated，非整卡占用。',
        '\n## 实现、监督与审计\n',
        '- E1 `convgru_baseline`：原 RecurrentLogEVDecoder，K=3、每步至多 2 EV、channel 0.90/40，final_progressive caps=1.5/3.0。',
        '- E2 `lree_1ev_native`：16D LREE，K=3、每步至多 1 EV，原生三步教师。E3 `lree_1ev_prog`：相同架构，最终教师曝光对齐一次后以 2/4/8 封顶，包含最后一步封顶。',
        '- 共享 Decoder 为三层 3×3 Conv，前两层 GroupNorm/SiLU，hidden=32；Encoder 为两层 3×3 Conv，隐藏层 SiLU，输出层零初始化。标准 BPTT 无 detach；最后一步的 latent 更新本身不影响当前最终图像，之前的反馈通过后续解码回传梯度。零初始化令 Encoder 第一层在首次反向时梯度为零，输出层可学习，第二次更新即可到达第一层；单元测试覆盖此行为。',
        '- 全部新组：1–8500 步跳过 Decoder、冻结 latent/Decoder/Encoder；8501–10000 步固定基础六类参数，仅训练 latent 与 Decoder/Encoder。α=0.05、β=0.1，逐步权重 0.2/0.3/0.5，channel 蒸馏阈值 0.985，未截断通道 L1 不 clamp，共识关闭。增密窗口 [200,5000)，最多 50,000 点。',
        '- `losses.py` 已有逐通道未 clamp L1、逐步对数 Charbonnier 与标准 BPTT 路径，本轮直接复用，无需改变原公式。所有新增配置写入 config/checkpoint；旧架构的参数形状及缺省配置规则保持。',
        f"- 指定 Python、OMP_NUM_THREADS=2 下完整 **{report['unit_tests']} 项测试全部通过**。真实旧 checkpoint 两场景共 {sum(v['arrays'] for v in report['legacy_compatibility'].values())} 个导出浮点数组重渲染后逐元素一致。",
        f"- {report['original_artifacts_stat_unchanged']} 个原有输出文件的大小/mtime 不变；复用数据、先验、旧 checkpoint/渲染等 {report['reused_artifacts_sha256_unchanged']} 个文件 SHA256 不变。六组 8500→8501→10000 的基础参数、buffer、SH、Adam 状态及学习率逐元素不变；latent 与网络均更新，Stage 1 蒸馏/latent/decoder 梯度为零，Stage 2 激活步梯度非零。全部训练和渲染无非有限值、无单调性违规。",
        '\n## 评测协议\n',
        '沿用独立数据副本和训练专用 RecurrentHDR 缓存；留出视角无先验，训练不读 EXR。线性 LDR 对 clamp 后预测计算 PSNR/SSIM。HDR 使用所有 LDR RGB 位于 [0.05,0.85] 的像素进行中位数曝光对齐；μ=5000、每视角 GT RGB P99；饱和区 Log-HDR 使用原线性阈值约 0.8900055 和 log1p(GT max) 峰值。五视角指标等权平均，近饱和 MSE 汇总最大目标通道位于 (0.8900055,0.999) 的 RGB 元素误差与计数。训练的 channel 0.985 阈值没有改变评测区域。',
        '\n## 复现产物\n',
        '- [完整指标及审计 JSON](outputs/lree_1ev_report/results.json)',
        '- [主要指标 CSV](outputs/lree_1ev_report/metrics.csv)',
        '- [有效 EV 完整分布 CSV](outputs/lree_1ev_report/ev_distributions.csv)',
        '- [全部训练与渲染命令](outputs/lree_1ev_report/commands.sh)',
        '- [源代码哈希与运行记录](outputs/lree_1ev_report/manifest.json)',
        '- [完整测试日志](outputs/lree_1ev_report/unit_tests.log)',
        '- [运行脚本](scripts/run_lree_1ev.py) / [汇总脚本](scripts/summarize_lree_1ev.py)',
        '- [实验 checkpoint 与渲染](outputs/lree_1ev_10k/) / [修改前源码备份](outputs/lree_1ev_report/source_before/)']
    (ROOT/'LREE_1EV_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
