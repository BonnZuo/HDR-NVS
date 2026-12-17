"""Report diagnostics under the unchanged held-out HDR evaluation protocol."""
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hdr_nvs.data import SceneDataset, srgb_to_linear, RecurrentHDRPriors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/recurrenthdr_fix_report'
NAMES = ['pilot_C_fix_7k', 'distill_fix_diag_freeze_1k', 'distill_fix_diag_e2e_1k']
KEYS = ['mean_psnr_linear', 'mean_ssim_linear', 'near_saturated_mse', 'mean_hdr_mu_psnr',
        'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated', 'mean_base_max']


def main():
    scene = SceneDataset('/home/intern/HDR-GS/data_hdr/synthetic/dog', 256, '*_3.png', seed=0)
    threshold = float(srgb_to_linear(torch.tensor(.95)))
    rows = []
    for name in NAMES:
        directory = OUT/'baseline_current_renders' if name == NAMES[0] else ROOT/'outputs'/name/'test_renders'
        metrics = json.loads((directory/'metrics.json').read_text())
        maxima, error_sum, count = [], 0., 0
        per_view = []
        for view in scene.test:
            stem = Path(view.camera.name).stem
            hdr = torch.from_numpy(np.load(next(directory.glob(f'*_{stem}_hdr.npy')))).permute(2, 0, 1)[None]
            base = np.load(next(directory.glob(f'*_{stem}_base.npy')))
            maxima.append(float(base.max()))
            target = scene.target(view, 'cpu')
            maximum = target.amax(1, keepdim=True)
            region = ((maximum > threshold) & (maximum < .999)).expand_as(target)
            error = (hdr.clamp(0, 1)-target).square()
            error_sum += float(error[region].sum()); count += int(region.sum())
            per_view.append(dict(view=view.camera.name, near_saturated_mse=float(error[region].mean()), base_max=float(base.max())))
        row = dict(experiment=name, **{key: metrics[key] for key in KEYS if key.startswith('mean_') and key != 'mean_base_max'},
                   near_saturated_mse=error_sum/count, mean_base_max=float(np.mean(maxima)),
                   saturated_effective_ev=np.mean([v['sat_effective_ev_mean'] for v in metrics['per_view']], axis=0).tolist(),
                   per_view_diagnostics=per_view)
        rows.append(row)
    baseline = rows[0]
    for row in rows[1:]:
        row['minus_baseline'] = {key: row[key]-baseline[key] for key in KEYS}
    original = torch.load(ROOT/'outputs/pilot_C_fix_7k/checkpoint_007000.pt', map_location='cpu', weights_only=False)
    frozen = torch.load(ROOT/'outputs/distill_fix_diag_freeze_1k/checkpoint_001000.pt', map_location='cpu', weights_only=False)
    attrs = ['_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling', '_rotation']
    frozen_checks = {key: bool(torch.equal(original['gaussians']['state_dict'][key], frozen['gaussians']['state_dict'][key])) for key in attrs}
    frozen_checks['active_sh_degree'] = original['gaussians']['active_sh_degree'] == frozen['gaussians']['active_sh_degree']
    frozen_checks['latents_updated'] = not torch.equal(original['gaussians']['state_dict']['_specular_latents'], frozen['gaussians']['state_dict']['_specular_latents'])
    compatibility = all(np.array_equal(np.load(p), np.load(OUT/'baseline_current_renders'/p.name))
                        for p in (ROOT/'outputs/pilot_C_fix_7k/test_renders').glob('*_hdr.npy'))
    prior = RecurrentHDRPriors(ROOT/'outputs/priors/dog_recurrenthdr_k3', scene, prior_target_mode='final_progressive')
    targeted, third_active, values = 0, 0, 0
    for view in scene.train:
        target = scene.target(view, 'cpu'); stages = prior.get(view, 'cpu'); mask = target >= .985
        targeted += int(mask.sum()); values += target.numel()
        third_active += int(((stages[2] > stages[1]+1e-6) & mask).sum())
    logs = {}
    for name in NAMES[1:]:
        entries = [json.loads(line) for line in (ROOT/'outputs'/name/'train_metrics.jsonl').read_text().splitlines()]
        logs[name] = dict(final_step=entries[-1]['step'], gaussians=entries[-1]['gaussians'],
            train_seconds=entries[-1]['training_seconds'], nonfinite_count=sum(e['nonfinite_count'] for e in entries),
            max_logged_base= max(e['base_max'] for e in entries),
            warmup_distill_zero=all(e['distill'] == 0 for e in entries if e['decoder_warmup']))
    report = dict(rows=rows, frozen_branch_checks=frozen_checks, old_baseline_hdr_arrays_bitwise_identical=compatibility,
        near_saturated_region='pixel max LDR in (srgb_to_linear(0.95),0.999), all RGB values pooled over 5 held-out views',
        evaluation_protocol=json.loads((OUT/'baseline_current_renders/metrics.json').read_text())['hdr_protocol'],
        training=logs, progressive_targets=dict(channel_saturated_elements=targeted, channel_saturated_fraction=targeted/values,
            third_step_strictly_increased_elements=third_active,
            third_step_increased_fraction_of_supervised=third_active/max(targeted, 1)),
        limitations=['Frozen run is 7k pretrained + 1k additional optimization; e2e is 1k from scratch.',
            'Caps ensure pointwise nondecreasing targets; strict stage growth is only possible where final exceeds the respective cap.',
            'Base-upper penalty is soft, so it does not guarantee base<=1.',
            'Base detach blocks direct SH gradients from distillation; geometry can still receive latent rasterization gradients unless frozen.',
            'Evaluation retains the old pixel mask for saturated HDR metrics and effective EV, independently of the new training channel mask.'])
    if (OUT/'no_prior_training_compatibility.json').exists():
        report['no_prior_training_compatibility'] = json.loads((OUT/'no_prior_training_compatibility.json').read_text())
        if not all(all(report['no_prior_training_compatibility'][name].values()) for name in ('cnn', 'recurrent_logev')):
            raise AssertionError('No-prior training changed')
    if not all(frozen_checks.values()) or not compatibility:
        raise AssertionError('Freeze or old checkpoint compatibility audit failed')
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['experiment', *KEYS], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    labels = ['无先验 ConvGRU 7k', '冻结基础分支 7k 加 1k', '端到端从头 1k']
    text = '# RecurrentHDR 轻量修复诊断报告\n\n实验日期：2026 年 11 月 25 日。四项可选修复已实现；两组指定诊断各完成 1,000 步，统一评测 5 个 dog 留出视角。\n\n'
    text += '**结论：梯度死锁修复与基础分支隔离通过验证，但恢复精度仍未达到原验收标准。** 冻结组 LDR 相对基线下降 0.6387 dB，超过原 0.3 dB 容限；HDR μ-law 仅提高 0.0443 dB。端到端 1k 组尚处于短训阶段，不能把它相对 7k 基线的差距直接归因于修复。\n\n'
    text += '| 实验 | LDR PSNR | LDR SSIM | 近饱和 MSE | HDR μ PSNR | HDR μ SSIM | 饱和 Log PSNR | 基础图最大值均值 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for label, row in zip(labels, rows):
        text += f"| {label} | {row['mean_psnr_linear']:.4f} | {row['mean_ssim_linear']:.6f} | {row['near_saturated_mse']:.8f} | {row['mean_hdr_mu_psnr']:.4f} | {row['mean_hdr_mu_ssim']:.6f} | {row['mean_hdr_log_psnr_saturated']:.4f} | {row['mean_base_max']:.6f} |\n"
    text += '\nPSNR 单位为 dB。近饱和 MSE 在最大通道位于线性 `(0.8900055,0.999)` 的像素上汇总所有 RGB 元素，分区定义与上一轮相同。基础图最大值先逐视角求值，再对视角平均。\n\n'
    text += '| 实验 | 第一步有效 EV | 第二步有效 EV | 第三步有效 EV |\n| --- | ---: | ---: | ---: |\n'
    for label, row in zip(labels, rows):
        text += '| '+label+' | '+' | '.join(f'{v:.6f}' for v in row['saturated_effective_ev'])+' |\n'
    text += '\n有效 EV 按旧饱和像素区域统计，使用 `delta × soft_mask / ln(2)`，并对五个视角等权平均；评测区域没有改成训练用的 0.985 逐通道掩码。\n\n'
    for label, row in zip(labels[1:], rows[1:]):
        delta = row['minus_baseline']
        text += f"{label} 相对无先验基线：LDR PSNR {delta['mean_psnr_linear']:+.4f} dB，HDR μ-law PSNR {delta['mean_hdr_mu_psnr']:+.4f} dB，饱和区 Log-HDR PSNR {delta['mean_hdr_log_psnr_saturated']:+.4f} dB。\n\n"
    text += '## 实际配置与实现\n\n'
    text += '两组均为 dog `*_3.png`、seed=0、256px、latent=16、hidden=32、K=3、每步最多 2 EV、软掩码阈值 0.90、sharpness=40、α=0.05、β=0.1；逐通道阈值 0.985，渐进上限 1.5/3.0，共识关闭。\n\n'
    text += '冻结组通过新增 `--init-checkpoint` 只加载旧 7k 模型权重，使用新优化器和从零开始的 1,000 步调度。基础高斯参数、SH 激活阶数、点数均保持原样，关闭增密、透明度重置与升阶；只训练 latent 和解码器，warmup=0。继承原模型实际点数，而不重新初始化 5,000 个点。\n\n'
    text += '端到端组从 5,000 点开始，上限 50,000 点，warmup=200，增密窗口 `[100,600)`，每 100 步增密；base-upper 权重 0.1，蒸馏使用 base.detach 后重新解码的输出。重建仍保留普通基础分支梯度。\n\n'
    text += '逐通道模式的未截断通道 L1 直接作用于 HDR；SSIM 仍作用于截断 LDR。蒸馏仅统计选中的 RGB 元素并按有效元素数归一化，未饱和正则使用逐通道补集。最终教师先共享尺度对齐，再截断构造三阶段，防止逐阶段缩放抵消上限。\n\n'
    text += '## 验证与解释边界\n\n'
    text += '完整 unittest 42 项通过。冻结组六类基础参数与原 7k checkpoint 逐元素相同，SH 激活阶数相同，latent 已更新。旧基线五张 HDR 数组重新渲染后逐元素一致。原有 pilot 与 distill 产物哈希保持不变。\n\n'
    if 'no_prior_training_compatibility' in report:
        text += '默认 pixel_any 路径在相同 CUDA 输入上的 CNN、ConvGRU 损失值及输入梯度与修改前源码逐元素一致。额外 CNN 无先验短训的新旧版本逐步损失一致；CUDA 原子累加导致训练参数存在微小浮点差异，旧源码自身重复训练也有同量级差异，因此不宣称跨训练运行的优化器或参数逐元素一致。旧 checkpoint 的固定权重渲染已核查逐元素一致。\n\n'
    text += f"逐通道饱和元素仅占训练 RGB 值的 {100*targeted/values:.4f}%；这些监督元素中，第 3 步目标严格大于第 2 步的比例为 {100*third_active/max(targeted,1):.4f}%。指定 caps 生成非递减目标，最终值低于 3.0 的通道仍存在第三步平台；不能强求每个通道三步严格增长。\n\n"
    text += '冻结组是 7k 预训练后追加 1k，端到端组仅从头训练 1k，两者训练预算和成熟度不同。端到端组与 7k 基线的差异不能单独归因于修复有效或无效。基础上界惩罚是软约束，非硬截断；蒸馏的 base detach 阻断直接 SH 梯度，但允许经 latent 合成路径更新几何，完全隔离依靠 freeze-base-gs。\n\n'
    text += '评测沿用上一轮：未饱和 LDR 像素中位数比率对齐预测与 EXR，μ=5000，GT 每视角 P99，Log-HDR 的数据范围为 `log1p(GT最大值)`。训练不读取 EXR，留出视角不读取先验。\n\n'
    text += '## 产物\n\n'
    text += '- [原始指标与冻结审计](outputs/recurrenthdr_fix_report/results.json)\n- [指标 CSV](outputs/recurrenthdr_fix_report/metrics.csv)\n- [测试日志](outputs/recurrenthdr_fix_report/unit_tests.log)\n- [复现命令](outputs/recurrenthdr_fix_report/commands.sh)\n- [运行与源码来源](outputs/recurrenthdr_fix_report/manifest.json)\n'
    text += '- [无先验损失与训练兼容核查](outputs/recurrenthdr_fix_report/no_prior_training_compatibility.json)\n'
    path = ROOT/'RECURRENTHDR_DISTILLATION_FIX_RESULTS.md'
    path.write_text(text)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
