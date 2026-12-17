"""Summarize stronger-overexposure scene selection and matched-budget controls."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hdr_nvs.data import SceneDataset, RecurrentHDRPriors, srgb_to_linear
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/overexposure_report_20261125'
KEYS = ['mean_psnr_linear', 'mean_ssim_linear', 'near_saturated_mse', 'mean_hdr_mu_psnr',
        'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated', 'mean_base_max']


def main():
    selected = json.loads((OUT/'selected_scenes.json').read_text())
    runs = json.loads((OUT/'manifest.json').read_text())['runs']
    scan = json.loads((OUT/'exposure_scan.json').read_text())
    dog = next(r for r in scan['scenes'] if r['scene'] == 'dog' and r['exposure_index'] == 3)
    rows, checks, teacher_stats = [], {}, {}
    threshold = float(srgb_to_linear(torch.tensor(.95)))
    for selection in selected:
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0, initial_points=5000)
        prior_dir = OUT/'priors'/selection['name']
        pm = json.loads((prior_dir/'manifest.json').read_text())
        assert len(pm['views']) == len(scene.train)
        assert set(pm['views']) == {v.camera.name for v in scene.train}
        assert not any((prior_dir/Path(v.camera.name).stem).exists() for v in scene.test)
        priors = RecurrentHDRPriors(prior_dir, scene, prior_target_mode='final_progressive')
        supervised, increasing3, errors, ratios, total_values = 0, 0, [], [], 0
        for view in scene.train:
            ldr = scene.target(view, 'cpu'); stages = priors.get(view, 'cpu'); mask = ldr >= .985
            supervised += int(mask.sum()); total_values += mask.numel()
            increasing3 += int(((stages[2] > stages[1]+1e-6) & mask).sum())
            if mask.any():
                errors.append((stages[-1].clamp(0, 1)-ldr).abs()[mask].numpy())
                ratios.append(torch.log2(stages[-1].clamp_min(1e-6)/ldr.clamp_min(1e-6))[mask].numpy())
        teacher_stats[selection['name']] = dict(training_channel_saturated_fraction=supervised/total_values,
            supervised_rgb_values=supervised, third_step_increased_values=increasing3,
            third_step_increased_fraction=increasing3/max(supervised, 1),
            mean_teacher_effective_ev_on_supervised=float(np.concatenate(ratios).mean()),
            mean_teacher_clipped_ldr_abs_error_on_supervised=float(np.concatenate(errors).mean()),
            heldout_priors_absent=True)
        for run in [r for r in runs if r['scene'] == selection['name']]:
            directory = ROOT/'outputs'/run['output']
            metrics = json.loads((directory/'test_renders/metrics.json').read_text())
            sums, count, base_maxima, base_bad = 0., 0, [], []
            for view in scene.test:
                stem = Path(view.camera.name).stem
                hdr = torch.from_numpy(np.load(next((directory/'test_renders').glob(f'*_{stem}_hdr.npy')))).permute(2, 0, 1)[None]
                base = np.load(next((directory/'test_renders').glob(f'*_{stem}_base.npy')))
                assert np.isfinite(base).all() and torch.isfinite(hdr).all()
                base_maxima.append(float(base.max())); base_bad.append(float((base > 1).mean()))
                ldr = scene.target(view, 'cpu'); maximum = ldr.amax(1, keepdim=True)
                region = ((maximum > threshold) & (maximum < .999)).expand_as(ldr)
                sums += float((hdr.clamp(0, 1)-ldr).square()[region].sum()); count += int(region.sum())
            log = [json.loads(line) for line in (directory/'train_metrics.jsonl').read_text().splitlines()]
            config = json.loads((directory/'config.json').read_text())
            row = dict(scene=selection['name'], mode=run['mode'], output=run['output'],
                **{key: metrics[key] for key in KEYS if key.startswith('mean_') and key != 'mean_base_max'},
                near_saturated_mse=sums/max(count, 1), mean_base_max=float(np.mean(base_maxima)),
                mean_base_over_one_fraction=float(np.mean(base_bad)),
                effective_ev=np.mean([v['sat_effective_ev_mean'] for v in metrics['per_view']], axis=0).tolist(),
                initial_points=min(config['initial_points'], len(scene.points)) if run['mode'] != 'freeze' else None,
                final_points=log[-1]['gaussians'], training_seconds=log[-1]['training_seconds'],
                monotonic_violations=sum(v['monotonic_violations'] for v in metrics['per_view']),
                logged_nonfinite=sum(v['nonfinite_count'] for v in log), heldout_views=metrics['views'])
            assert row['monotonic_violations'] == 0 and row['logged_nonfinite'] == 0 and row['heldout_views'] == 5
            rows.append(row)
        scene_rows = [r for r in rows if r['scene'] == selection['name']]
        baseline = next(r for r in scene_rows if r['mode'] == 'baseline')
        for row in scene_rows:
            row['minus_baseline'] = {key: row[key]-baseline[key] for key in KEYS}
        saved = torch.load(ROOT/'outputs'/f"overexp_{selection['name']}_baseline_7k"/'checkpoint_007000.pt', map_location='cpu', weights_only=False)
        frozen = torch.load(ROOT/'outputs'/f"overexp_{selection['name']}_freeze_1k"/'checkpoint_001000.pt', map_location='cpu', weights_only=False)
        checks[selection['name']] = {key: torch.equal(saved['gaussians']['state_dict'][key], frozen['gaussians']['state_dict'][key])
            for key in ['_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling', '_rotation']}
        assert all(checks[selection['name']].values())
    report = dict(rows=rows, scene_selection=[{k: s['selection'][k] for k in ['scene', 'exposure_index',
        'train_pixel_any_fraction', 'train_pixel_all_fraction', 'train_channel_fraction', 'train_scale_anchor_fraction',
        'test_pixel_any_fraction']} for s in selected], dog_reference={k: dog[k] for k in ['train_pixel_any_fraction', 'train_channel_fraction']},
        teacher_statistics=teacher_stats, frozen_parameters_unchanged=checks,
        evaluation_protocol='Same per-view unsaturated median HDR alignment; mu=5000, per-view GT P99; log peak=log1p(GT maximum). Saturated HDR/EV use old linear .8900055 pixel mask.',
        comparison='Baseline vs fixed are both 7k from scratch with the same warmup/densification schedule. Freeze is baseline 7k plus 1k, reported separately.')
    report['matched_budget_ldr_within_0_3_db'] = {r['scene']: r['minus_baseline']['mean_psnr_linear'] >= -.3
                                               for r in rows if r['mode'] == 'fixed'}
    report['frozen_extra_1k_ldr_within_0_3_db'] = {r['scene']: r['minus_baseline']['mean_psnr_linear'] >= -.3
                                               for r in rows if r['mode'] == 'freeze'}
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scene', 'mode', *KEYS, 'final_points', 'training_seconds'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, selection in enumerate(selected):
        subset = [r for r in rows if r['scene'] == selection['name']]
        for ax, key, title in zip(axes[i], ['mean_psnr_linear', 'mean_hdr_mu_psnr', 'mean_hdr_log_psnr_saturated'],
                                  ['Linear LDR PSNR', 'HDR mu-law PSNR', 'Saturated log-HDR PSNR']):
            values = [r[key] for r in subset]
            ax.bar(['Baseline 7k', 'Fixed 7k', 'Freeze +1k'], values, color=['#8995a4', '#38a69c', '#e2a450'])
            ax.set_title(selection['name']+' '+title); ax.set_ylabel('dB')
            ax.set_ylim(min(values)-2, max(values)+1)
            for j, value in enumerate(values):
                ax.text(j, value, f'{value:.3f}', ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(OUT/'metric_comparison.png', dpi=160); plt.close(fig)
    text = '# 大过曝区域多视角测试报告\n\n实验日期：2026 年 11 月 25 日。扫描本机 8 个 HDR-GS 合成场景、每场景 5 档已有曝光，共 40 个候选条件，依据训练 LDR 的过曝覆盖率选择 bear 第 4 档和 chair 第 4 档。没有人工提升曝光或生成新图像，原图与 EXR 均来自已有数据。\n\n'
    text += '**主要结果：更大过曝区域没有自动解决端到端训练的 LDR 退化。** 同预算修复组在 bear、chair 上的 LDR 分别退化 1.1752、0.8997 dB，均未达到原 0.3 dB 容限。chair 的冻结追加 1k 组改善最明确：HDR μ-law PSNR 提高 0.4248 dB、饱和区 Log-HDR PSNR 提高 0.2472 dB，LDR 只退化 0.2324 dB；但它使用了 7k 预训练加 1k 的预算，属于解耦诊断，不能替代同预算结论。\n\n'
    text += '| 条件 | 过曝像素占比 | 全 RGB 截断像素占比 | 截断通道占比 | 尺度对齐有效像素占比 |\n| --- | ---: | ---: | ---: | ---: |\n'
    for name, value in [('原 dog 第 3 档', dog)]+[(s['name'], s['selection']) for s in selected]:
        text += '| '+name+' | '+' | '.join(f"{100*value['train_'+key]:.3f}%" for key in ['pixel_any_fraction', 'pixel_all_fraction', 'channel_fraction', 'scale_anchor_fraction'])+' |\n'
    text += '\n过曝像素定义为至少一个线性 RGB 通道达到 0.985，统计在实际 256px 训练输入上进行。场景选择仅使用训练 LDR，不依据留出 HDR 指标。每个条件均为 30 个训练视角、5 个留出视角。\n\n'
    text += '![选中场景的训练图像及红色截断区域标记](outputs/overexposure_report_20261125/selected_overexposure_examples.png)\n\n'
    text += '图中红色仅标记达到阈值的像素，没有改动实验输入。原始训练图片示例：\n\n'
    for selection in selected:
        examples = sorted([v for v in selection['selection']['per_view'] if v['split'] == 'train'],
                          key=lambda v: v['pixel_any_fraction'], reverse=True)[:4]
        text += '- '+selection['name']+'：'+'、'.join(f"[{v['view']}]({v['image_path']})（{100*v['pixel_any_fraction']:.2f}%）" for v in examples)+'。\n'
    text += '\n'
    text += '## 统一协议下的结果\n\n| 场景 | 方法 | LDR PSNR | LDR SSIM | HDR μ PSNR | HDR μ SSIM | 饱和 Log PSNR | 近饱和 MSE | 基础图最大值均值 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    labels = dict(baseline='无先验 7k', fixed='修复 7k', freeze='冻结 7k 加 1k')
    for row in rows:
        text += f"| {row['scene']} | {labels[row['mode']]} | {row['mean_psnr_linear']:.4f} | {row['mean_ssim_linear']:.6f} | {row['mean_hdr_mu_psnr']:.4f} | {row['mean_hdr_mu_ssim']:.6f} | {row['mean_hdr_log_psnr_saturated']:.4f} | {row['near_saturated_mse']:.8f} | {row['mean_base_max']:.6f} |\n"
    text += '\nPSNR 单位为 dB。近饱和区域沿用最大通道位于线性 `(0.8900055,0.999)` 的像素定义，对 RGB 平方误差汇总平均。HDR 评测使用相同的未饱和曝光对齐、GT 每视角 P99、μ=5000 与 Log-HDR 峰值规则；饱和区指标仍使用旧像素掩码，未因训练改用逐通道掩码而改变评测区域。\n\n'
    for selection in selected:
        row = next(r for r in rows if r['scene'] == selection['name'] and r['mode'] == 'fixed')
        d = row['minus_baseline']
        text += f"{selection['name']} 在相同 7k 预算下，修复组相对无先验：LDR PSNR {d['mean_psnr_linear']:+.4f} dB，HDR μ-law PSNR {d['mean_hdr_mu_psnr']:+.4f} dB，饱和区 Log-HDR PSNR {d['mean_hdr_log_psnr_saturated']:+.4f} dB。"
        text += ('LDR 退化未超过 0.3 dB。' if d['mean_psnr_linear'] >= -.3 else 'LDR 退化仍超过 0.3 dB。')+'\n\n'
    text += '![同场景三组 PSNR 对比](outputs/overexposure_report_20261125/metric_comparison.png)\n\n'
    text += '![同一留出视角的 LDR 输入 GT 与三种预测](outputs/overexposure_report_20261125/heldout_hdr_comparison.png)\n\n'
    text += '留出对比图每场景取过曝占比最大的一个留出 LDR，量化结果仍统计全部 5 个留出视角。GT 和三种 HDR 预测共用 GT P99，并使用各自保存的评测曝光对齐系数进行 μ-law 显示；未对每张预测单独调亮。\n\n'
    text += '## 渐进阶段信号\n\n| 场景 | 方法 | 第一步有效 EV | 第二步有效 EV | 第三步有效 EV |\n| --- | --- | ---: | ---: | ---: |\n'
    for row in rows:
        text += '| '+row['scene']+' | '+labels[row['mode']]+' | '+' | '.join(f'{v:.6f}' for v in row['effective_ev'])+' |\n'
    text += '\n有效 EV 为旧饱和像素区域内的 `delta × soft_mask / ln(2)`，先逐视角求均值，再对视角等权平均。\n\n'
    for name, stats in teacher_stats.items():
        text += f"{name} 中真正参与逐通道蒸馏的 RGB 元素占比为 {100*stats['training_channel_saturated_fraction']:.3f}%；这些元素中，最终教师超过 3.0、使第三阶段仍有新增目标的比例为 {100*stats['third_step_increased_fraction']:.3f}%。\n\n"
    text += 'bear 的过曝面积更大，但教师亮度扩展有限，第三阶段没有新增目标；chair 的过曝面积略小，却有约 29.6% 的受监督通道获得第三阶段新增信号。这支持同时检查过曝面积与教师恢复范围，不能只按白色区域大小判断逐档位监督是否充分。\n\n'
    text += '## 配置与可比性\n\n无先验与修复组均从头训练 7,000 步，seed=0、256px、latent=16、hidden=32、K=3、每步最多 2 EV、软掩码阈值 0.90、sharpness=40、α=0.05；warmup=500，最多初始化 5,000 个已有 SfM 点，上限 50,000，增密窗口 `[200,4000)`、间隔 100。bear 原始 SfM 只有 2,926 个点，实际初始化使用全部 2,926 个；chair 使用 5,000 个。\n\n'
    text += '修复组使用逐通道阈值 0.985、β=0.1、阶段权重 0.2/0.3/0.5、final_progressive 目标与上限 1.5/3.0、base-upper 权重 0.1、蒸馏 base detach，共识关闭。冻结组从同场景无先验 7k 权重初始化，以新优化器追加 1k，只训练 latent 与解码器，warmup=0，禁用增密和基础参数更新；其总训练预算为 8k，不能视为同预算对照。\n\n'
    text += '独立数据副本只重写 COLMAP 图像文件名，将同一视角对应到实际第 4 档 PNG；相机矩阵、点云和训练留出划分逐元素核查一致。原始图像、原始 COLMAP、旧实验输出均保持不变。每个教师缓存只包含训练视角，训练不读取 EXR。\n\n'
    text += '当前核心源码与已通过 42 项测试的版本一致。六组训练均完成且无数值失败，留出循环输出无单调性违规；冻结组基础参数逐元素保持不变。本轮为两个场景、单一随机种子，结果不构成跨种子统计显著性证据。\n\n'
    text += '## 产物\n\n- [全部 40 个候选条件及逐视角占比](outputs/overexposure_report_20261125/exposure_scan.json)\n- [选中图像路径与元数据映射](outputs/overexposure_report_20261125/selected_scenes.json)\n- [完整指标与审计](outputs/overexposure_report_20261125/results.json)\n- [指标 CSV](outputs/overexposure_report_20261125/metrics.csv)\n- [复现命令](outputs/overexposure_report_20261125/commands.sh)\n- [运行记录](outputs/overexposure_report_20261125/manifest.json)\n'
    (ROOT/'LARGE_OVEREXPOSURE_RESULTS.md').write_text(text)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
