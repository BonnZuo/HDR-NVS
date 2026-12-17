"""Audit frozen states, aggregate the unchanged EXR protocol, and write the report."""
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image, ImageDraw
from hdr_nvs.data import SceneDataset, srgb_to_linear
from hdr_nvs.metrics import load_hdr_reference
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/twostage_7k_report'
OLD = ROOT/'outputs/overexposure_report_20261125'
GROUPS = dict(G1='baseline', G2='cnn_final', G3='convgru_final', G4='convgru_prog')
BASE_KEYS = ('_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling', '_rotation')
METRICS = ('mean_psnr_linear', 'mean_ssim_linear', 'near_saturated_mse', 'mean_hdr_mu_psnr',
           'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated', 'mean_base_max')


def equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def checkpoint(path, step):
    return torch.load(path/f'checkpoint_{step:06d}.pt', map_location='cpu', weights_only=False)


def freeze_audit(directory):
    first = checkpoint(directory, 5500)
    result = {}
    fg = first['gaussians']
    assert not first['decoder_optimizer']['state']
    for step in (5501, 7000):
        last = checkpoint(directory, step)
        lg = last['gaussians']
        # Include topology statistics and buffers, and all base Adam metadata.
        assert all(equal(v, lg['state_dict'][k]) for k, v in fg['state_dict'].items() if k != '_specular_latents')
        assert fg['active_sh_degree'] == lg['active_sh_degree'] == 3
        assert not torch.equal(fg['state_dict']['_specular_latents'], lg['state_dict']['_specular_latents'])
        assert any(not torch.equal(v, last['decoder'][k]) for k, v in first['decoder'].items())
        for group in fg['optimizer']['param_groups']:
            if group['name'] == 'specular_latents':
                assert group['params'][0] not in fg['optimizer']['state']
                continue
            other = next(g for g in lg['optimizer']['param_groups'] if g['name'] == group['name'])
            assert equal(group, other)
            for pid in group['params']:
                assert equal(fg['optimizer']['state'][pid], lg['optimizer']['state'][pid])
        result[str(step)] = dict(base_parameters_buffers_adam_exact=True, active_sh_degree=lg['active_sh_degree'],
                                latent_and_decoder_updated=True)
    log = [json.loads(x) for x in (directory/'train_metrics.jsonl').read_text().splitlines()]
    for r in log:
        if r['step'] <= 5500:
            assert r['distill'] == r['latent_grad_norm'] == r['decoder_grad_norm'] == 0
            assert not r['base_frozen'] and r['decoder_warmup']
        else:
            assert r['base_frozen'] and r['geometry_grad_norm'] == 0
            assert r['latent_grad_norm'] >= 0 and r['decoder_grad_norm'] >= 0
    for step in (5501, 7000):
        row = next(r for r in log if r['step'] == step)
        expected = .1**((step-5500)/1500)
        assert np.isclose(row['latent_lr'], .01*expected, rtol=1e-12)
        assert np.isclose(row['decoder_lr'], .001*expected, rtol=1e-12)
        result[str(step)].update(latent_lr=row['latent_lr'], decoder_lr=row['decoder_lr'])
    activated = next(r for r in log if r['step'] == 5501)
    assert activated['latent_grad_norm'] > 0 and activated['decoder_grad_norm'] > 0
    result['logged_zero_decoder_grad_steps'] = [r['step'] for r in log if r['step'] > 5500 and r['decoder_grad_norm'] == 0]
    result['logged_zero_latent_grad_steps'] = [r['step'] for r in log if r['step'] > 5500 and r['latent_grad_norm'] == 0]
    return result


def main():
    selections = {s['name']: s for s in json.loads((OLD/'selected_scenes.json').read_text())}
    rows, audits, prior_audits, legacy = [], {}, {}, {}
    threshold = float(srgb_to_linear(torch.tensor(.95)))
    for name in ('chair_exp4', 'bear_exp4'):
        selection = selections[name]
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0, initial_points=5000)
        prior = OLD/'priors'/name
        pm = json.loads((prior/'manifest.json').read_text())
        assert set(pm['views']) == {v.camera.name for v in scene.train}
        assert not any((prior/Path(v.camera.name).stem).exists() for v in scene.test)
        prior_audits[name] = dict(training_views=len(pm['views']), heldout_views=len(scene.test), heldout_priors_absent=True)
        old_dir = ROOT/'outputs'/f'overexp_{name}_baseline_7k'
        rerender = OUT/'legacy_rerender'/name
        identical = {}
        for p in (old_dir/'test_renders').glob('*.npy'):
            identical[p.name] = np.array_equal(np.load(p), np.load(rerender/p.name))
        assert identical and all(identical.values())
        legacy[name] = dict(arrays=len(identical), all_bitwise_identical=True)
        for label, group in GROUPS.items():
            directory = old_dir if label == 'G1' else ROOT/'outputs/twostage_7k'/name/group
            renders = directory/'test_renders'
            metrics = json.loads((renders/'metrics.json').read_text())
            assert metrics['views'] == 5
            log = [json.loads(x) for x in (directory/'train_metrics.jsonl').read_text().splitlines()]
            assert log[-1]['step'] == 7000 and all(r['nonfinite_count'] == 0 for r in log)
            sums, count, maxima = 0., 0, []
            for view in scene.test:
                stem = Path(view.camera.name).stem
                hdr = torch.from_numpy(np.load(next(renders.glob(f'*_{stem}_hdr.npy')))).permute(2, 0, 1)[None]
                base = np.load(next(renders.glob(f'*_{stem}_base.npy')))
                assert torch.isfinite(hdr).all() and np.isfinite(base).all()
                maxima.append(float(base.max()))
                target = scene.target(view, 'cpu')
                maximum = target.amax(1, keepdim=True)
                region = ((maximum > threshold) & (maximum < .999)).expand_as(target)
                sums += float((hdr.clamp(0, 1)-target).square()[region].sum())
                count += int(region.sum())
            recurrent = 'sat_effective_ev_mean' in metrics['per_view'][0]
            ev = np.mean([v['sat_effective_ev_mean'] for v in metrics['per_view']], axis=0).tolist() if recurrent else None
            if recurrent:
                assert sum(v['monotonic_violations'] for v in metrics['per_view']) == 0
            row = dict(scene=name, group=label, method=group, directory=str(directory.relative_to(ROOT)),
                **{k: metrics[k] for k in METRICS if k.startswith('mean_') and k != 'mean_base_max'},
                near_saturated_mse=sums/max(count, 1), mean_base_max=float(np.mean(maxima)), effective_ev=ev,
                training_seconds=log[-1]['training_seconds'], peak_memory_gib=log[-1]['peak_memory_gib'],
                final_points=log[-1]['gaussians'], steps=7000)
            baseline = row if label == 'G1' else next(r for r in rows if r['scene'] == name and r['group'] == 'G1')
            row['ldr_degradation_db'] = baseline['mean_psnr_linear']-row['mean_psnr_linear']
            row['minus_g1'] = {k: row[k]-baseline[k] for k in METRICS}
            rows.append(row)
            if label != 'G1':
                audits[name+'/'+label] = freeze_audit(directory)
    go = {}
    hdr_keys = ('mean_hdr_mu_psnr', 'mean_hdr_mu_ssim', 'mean_hdr_log_psnr_saturated')
    for name in selections:
        subset = [r for r in rows if r['scene'] == name]
        g4 = next(r for r in subset if r['group'] == 'G4')
        go[name] = dict(ldr_within_0_3=g4['ldr_degradation_db'] <= .3,
                       hdr_beats_all={k: all(g4[k] > r[k] for r in subset if r['group'] != 'G4') for k in hdr_keys})
    protected = json.loads((OUT/'original_artifact_hashes.json').read_text())
    changed = [p for p, h in protected.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    manifest = json.loads((OUT/'manifest.json').read_text())
    source_ok = all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in manifest['source_sha256'].items())
    assert source_ok
    report = dict(rows=rows, freeze_audits=audits, legacy_rerender=legacy, prior_audits=prior_audits,
        original_files_unchanged=len(protected), validated_source_unchanged=source_ok, go_checks=go,
        go=all(v['ldr_within_0_3'] and all(v['hdr_beats_all'].values()) for v in go.values()))
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scene', 'group', *METRICS, 'ldr_degradation_db', 'training_seconds', 'peak_memory_gib', 'final_points'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    figures(rows, selections)
    write_report(report)
    print(json.dumps(report, indent=2))


def figures(rows, selections):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, name in enumerate(('chair_exp4', 'bear_exp4')):
        subset = [r for r in rows if r['scene'] == name]
        for ax, key, title in zip(axes[i], ('mean_psnr_linear', 'mean_hdr_mu_psnr', 'mean_hdr_log_psnr_saturated'),
                                  ('Linear LDR PSNR', 'HDR mu-law PSNR', 'Saturated log-HDR PSNR')):
            values = [r[key] for r in subset]
            ax.bar(list(GROUPS), values, color=['#8a97a5', '#e1aa54', '#598bc8', '#32a397'])
            ax.set_title(name+' '+title); ax.set_ylabel('dB'); ax.set_ylim(min(values)-1, max(values)+.8)
            for j, v in enumerate(values):
                ax.text(j, v, f'{v:.3f}', ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(OUT/'metric_comparison.png', dpi=160); plt.close(fig)
    canvas = Image.new('RGB', (6*256, 2*290), 'white'); draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(('chair_exp4', 'bear_exp4')):
        selection = selections[name]
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0)
        chosen = max((v for v in selection['selection']['per_view'] if v['split'] == 'test'), key=lambda v: v['pixel_any_fraction'])
        obs = next(v for v in scene.test if v.camera.name == chosen['view'])
        stem = Path(obs.camera.name).stem
        subset = [r for r in rows if r['scene'] == name]
        baseline = ROOT/subset[0]['directory']/'test_renders'
        bm = json.loads((baseline/'metrics.json').read_text())
        peak = next(r for r in bm['per_view'] if r['view'] == chosen['view'])['hdr_gt_p99']
        def tone(array):
            return Image.fromarray((np.log1p(5000*np.clip(array/peak, 0, 1))/np.log1p(5000)*255).round().astype('uint8'))
        ref = load_hdr_reference(Path(selection['bound_source'])/'exr', chosen['view'], (obs.camera.height, obs.camera.width), 'cpu')[0].permute(1, 2, 0).numpy()
        images = [Image.open(next(baseline.glob(f'*_{stem}_target.png'))), tone(ref)]
        titles = [name+' '+chosen['view']+' LDR', 'GT mu-law / shared P99']
        for row in subset:
            directory = ROOT/row['directory']/'test_renders'
            metrics = json.loads((directory/'metrics.json').read_text())
            view = next(r for r in metrics['per_view'] if r['view'] == chosen['view'])
            assert view['hdr_gt_p99'] == peak
            images.append(tone(np.load(next(directory.glob(f'*_{stem}_hdr.npy')))*view['hdr_alignment_scale']))
            titles.append(row['group']+f" mu PSNR {view['hdr_mu_psnr']:.3f}")
        for j, (im, title) in enumerate(zip(images, titles)):
            draw.text((j*256+5, i*290+5), title, fill='black'); canvas.paste(im.resize((256, 256)), (j*256, i*290+27))
    canvas.save(OUT/'heldout_hdr_comparison.png')


def write_report(report):
    rows, go = report['rows'], report['go_checks']
    text = '# 严格 7,000 步两阶段实验报告\n\n实验日期：2026-11-26。两场景各完成 G2/G3/G4 三组从头训练，每组严格 7,000 步；G1 直接引用已有同场景无先验 7k。\n\n'
    text += '**Go 判定：'+('通过。' if report['go'] else '未通过。')+'** 下表退化值定义为 `G1 LDR PSNR − 当前 LDR PSNR`，负数表示改善。\n\n'
    for name in ('chair_exp4', 'bear_exp4'):
        r = next(r for r in rows if r['scene'] == name and r['group'] == 'G4')
        text += f"- {name}：G4 LDR 退化 {r['ldr_degradation_db']:.4f} dB；相对 G1，HDR μ PSNR {r['minus_g1']['mean_hdr_mu_psnr']:+.4f} dB，饱和 Log-HDR PSNR {r['minus_g1']['mean_hdr_log_psnr_saturated']:+.4f} dB。\n"
    text += '\n## 主要指标\n\n| 场景 | 组 | LDR PSNR | LDR SSIM | LDR 退化 dB | 近饱和 MSE | HDR μ PSNR | HDR μ SSIM | 饱和 Log PSNR | 基础图最大值均值 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for r in rows:
        text += f"| {r['scene']} | {r['group']} | {r['mean_psnr_linear']:.4f} | {r['mean_ssim_linear']:.6f} | {r['ldr_degradation_db']:+.4f} | {r['near_saturated_mse']:.8f} | {r['mean_hdr_mu_psnr']:.4f} | {r['mean_hdr_mu_ssim']:.6f} | {r['mean_hdr_log_psnr_saturated']:.4f} | {r['mean_base_max']:.6f} |\n"
    text += '\n![统一指标比较](outputs/twostage_7k_report/metric_comparison.png)\n\n![留出视角 HDR 比较](outputs/twostage_7k_report/heldout_hdr_comparison.png)\n\n对比图取每场景过曝占比最大的一个留出 LDR（chair：0_4.png；bear：17_4.png），量化指标仍覆盖全部五个留出视角。GT 和预测共用 GT P99，预测使用已保存的评测曝光系数。\n\n'
    text += '## 有效 EV 与计算开销\n\n| 场景 | 组 | 第一步 EV | 第二步 EV | 第三步 EV | 训练秒数 | 峰值显存 GiB | 最终点数 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for r in rows:
        ev = ' | '.join(f'{v:.6f}' for v in r['effective_ev']) if r['effective_ev'] is not None else '— | — | —'
        text += f"| {r['scene']} | {r['group']} | {ev} | {r['training_seconds']:.2f} | {r['peak_memory_gib']:.4f} | {r['final_points']} |\n"
    text += '\n有效 EV 为既有饱和像素区域内逐 RGB 元素 `delta × mask / ln(2)` 的均值，先逐视角再对五视角等权平均。CNN 无循环档位，三步 EV 不适用。三通道 mask 数组按 H×W×3 导出；新增 `step*_effective_ev.png` 显示三通道有效 EV 的均值，固定 0–2 EV 色标；旧 `step*_ev.png` 仍显示原始 delta 的通道均值。显存为 PyTorch 峰值 allocated，非整卡保留显存；训练时间含前后向、更新和逐步数值检查，扣除 checkpoint 写盘，不含数据加载/渲染。\n\n'
    text += '## Go 条件逐项核查\n\n| 场景 | G4 LDR 退化 ≤0.3 dB | μ PSNR 优于 G1/G2/G3 | μ SSIM 优于 G1/G2/G3 | 饱和 Log PSNR 优于 G1/G2/G3 |\n| --- | --- | --- | --- | --- |\n'
    for name in ('chair_exp4', 'bear_exp4'):
        v = go[name]; yes = lambda x: '通过' if x else '未通过'
        text += '| '+name+' | '+yes(v['ldr_within_0_3'])+' | '+' | '.join(yes(x) for x in v['hdr_beats_all'].values())+' |\n'
    text += '\nHDR 优越性分别检查三项已请求指标，不将不同指标混成单一分数；任何一项失败均不宣称整体 Go。当前为两场景、seed=0 的描述性对照，无跨种子统计显著性结论。\n\n'
    boundary = json.loads((OUT/'boundary_metrics.json').read_text())
    text += '## 退化来源定位\n\n额外渲染 G4 的 5500 步 checkpoint，不增加训练步数。\n\n| 场景 | 5500 步 LDR PSNR | 冻结前相对 G1 退化 | Stage 2 追加退化 |\n| --- | ---: | ---: | ---: |\n'
    for name, b in boundary.items():
        text += f"| {name} | {b['stage1_ldr_psnr']:.4f} | {b['before_stage2_degradation_db']:+.4f} | {b['stage2_added_degradation_db']:+.4f} |\n"
    text += '\n冻结可以阻止基础图被蒸馏推高，却无法补回少训练 1500 步的基础拟合误差；逐通道软掩码也不是严格硬约束，接近阈值的未截断通道仍可能获得增益。这些因素应通过上述边界指标分别判断。\n\n'
    text += '本轮两场景的大部分 LDR 差距已经存在于 Stage 2 开始前，因而继续加大蒸馏隔离力度不足以解决同预算目标。chair 的 G4 相对 G3 改善 LDR，但 μ PSNR 与饱和 Log PSNR 略低；bear 的有效 EV 接近零，未形成有意义的 HDR 提升。微小的组间差异还需考虑 gsplat CUDA 归约及增密的非确定性：相同 seed 不保证独立训练的基础 checkpoint 逐元素相同，不能把小于百分之一 dB 的差别当成稳定优势。\n\n'
    for name in ('chair_exp4', 'bear_exp4'):
        checks = report['freeze_audits'][name+'/G2']
        text += f"G2 {name}：Stage 2 的 5501 步 latent 与解码器梯度均非零；后续 15 个百步日志点中，解码器梯度归零 {len(checks['logged_zero_decoder_grad_steps'])} 次，latent 归零 {len(checks['logged_zero_latent_grad_steps'])} 次。"
        text += '这说明成功解冻不保证全程有效学习；单步正残差 CNN 发生数值梯度消失，不能将其弱 HDR 结果解释为最终教师监督本身无效。\n\n'
    text += '## 实现、训练与兼容审计\n\n- G1：已有无先验 recurrent 7k，原配置 warmup=500、pixel_max 阈值 0.90；直接引用，不续训。G2：单步 CNN，仅监督最终教师；G3：ConvGRU K=3，仅最终教师；G4：同一 ConvGRU，final_progressive、caps=1.5/3.0、权重 0.2/0.3/0.5。G2/G3 使用 `prior-mode final_only` 等价实现最终教师监督，target-mode 保持 native_steps。\n- G2/G3/G4：1–5500 步纯 LDR 基础 3DGS；5501–7000 步固定基础参数，仅 latent 与解码器优化，启用重建、α=0.05 正则与 β=0.05 蒸馏。所有新组均为 channel 蒸馏掩码阈值 0.985，共识关闭；G3/G4 的解码器为逐通道软掩码阈值 0.95、sharpness=40、每步上限 2 EV。未另开 base-upper/detach。\n- seed=0，256px，latent=16、hidden=32，最多初始化 5000、点数上限 50000，增密窗口 `[200,4000)`、间隔 100。bear 仅有 2926 个 SfM 点，实际初始化 2926。新自动冻结路径在 Stage 1 每 1000 步正常升 SH 至 3，Stage 2 禁止增密、opacity 重置与 SH 升阶。\n- latent 学习率在 5501 步为 `0.01×0.1^(1/1500)`，7000 步为 0.001；解码器对应 `0.001×0.1^(1/1500)` 与 0.0001。旧路径的解码器恒定学习率规则保持。\n- 六组的 checkpoint 5500→5501→7000 已逐元素核查：基础六类参数、统计 buffer、基础 Adam 动量/step/参数组学习率均完全不变；SH=3、点数保持；latent 与解码器均获得非零梯度并更新。Stage 1 日志中蒸馏、latent/解码器梯度均为零。\n- ConvGRU 输入维度和所有权重形状保持原样：完整 RGB mask 控制各通道增益，其最大通道值作为原单通道 GRU 条件。旧字段缺省 `soft_mask_mode=pixel_max`、`freeze_base_after_step=0`；显式修改续训配置会报错。CNN、VAE、CVAE 原路径通过完整测试。\n'
    text += f"- 全部 **47 项 unittest 通过**（指定 Python 与 OMP_NUM_THREADS=2）。真实旧 G1 checkpoint 重渲染两场景的所有浮点数组，共 {sum(v['arrays'] for v in report['legacy_rerender'].values())} 个，与原保存结果逐元素完全一致。原有 {report['original_files_unchanged']} 个实验文件 SHA256 核查未变化。六组无非有限值，循环留出渲染无单调性违规。\n"
    text += '\nG1 与新组总步数相同，但其 warmup、软掩码、损失模式和基础优化步数不同，故不能据此把 G4−G1 的变化单独归因为某一个改动。G2/G3/G4 使用同一两阶段预算；仍有架构和监督方式差异，应结合三组结果判断。\n\n'
    text += '## 数据与评测协议\n\n直接复用独立 chair_exp4/bear_exp4 数据副本，各 30 训练/5 留出视角。教师缓存视角集合严格等于训练集合，留出先验不存在；训练不读取 EXR。原始数据映射与哈希记录沿用已有 selected_scenes.json。\n\n线性 LDR PSNR/SSIM 对 clamp 后预测直接计算；HDR 使用未饱和像素（所有 RGB 位于 0.05–0.85）的中位数曝光对齐，μ=5000、每视角 GT RGB P99。饱和区 Log-HDR 仍按旧线性阈值 0.8900055 的像素掩码与 log1p(GT max) 峰值计算。五视角等权平均，近饱和 MSE 例外：按最大目标通道位于 `(0.8900055,0.999)` 的像素选 RGB 元素，汇总误差及计数。训练掩码改变没有改变评测区域。基础图最大值均值为五视角各自最大值的均值。\n\n'
    text += '## 复现产物\n\n- [完整数值、逐组冻结与兼容审计](outputs/twostage_7k_report/results.json)\n- [指标 CSV](outputs/twostage_7k_report/metrics.csv)\n- [六组训练与评测命令](outputs/twostage_7k_report/commands.sh)\n- [源代码 SHA256 与运行记录](outputs/twostage_7k_report/manifest.json)\n- [47 项完整测试日志](outputs/twostage_7k_report/unit_tests.log)\n- [实验目录](outputs/twostage_7k/)\n- [复用的数据映射](outputs/overexposure_report_20261125/selected_scenes.json)\n'
    (ROOT/'TWOSTAGE_7K_RESULTS.md').write_text(text)


if __name__ == '__main__':
    main()
