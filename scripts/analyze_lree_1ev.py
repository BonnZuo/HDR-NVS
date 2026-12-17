"""Append measured teacher-plateau and exposure-shifting diagnostics to the report."""
from datetime import datetime
import json
from pathlib import Path
import shlex
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from hdr_nvs.data import SceneDataset, RecurrentHDRPriors
from run_lree_1ev import ROOT, OUT, OLD, digest


def main():
    audit = {}
    results = json.loads((OUT/'results.json').read_text())
    for selected in json.loads((OLD/'selected_scenes.json').read_text()):
        name = selected['name']
        scene = SceneDataset(selected['bound_source'], 256, selected['image_glob'], seed=0, initial_points=5000)
        audit[name] = {}
        for mode in ('native_steps', 'ev1_progressive'):
            priors = RecurrentHDRPriors(OLD/'priors'/name, scene, prior_target_mode=mode)
            maxima, identical = [], np.zeros(2, dtype=int)
            for view in scene.train:
                stages = priors.get(view, 'cpu')
                maxima.append([float(t.max()) for t in stages])
                identical += [bool((a == b).all()) for a, b in zip(stages, stages[1:])]
                if mode == 'ev1_progressive':
                    assert all((b >= a).all() for a, b in zip(stages, stages[1:]))
                    assert all(float(t.max()) <= cap for t, cap in zip(stages, (2, 4, 8)))
            audit[name][mode] = dict(train_views=len(maxima),
                step_maxima_across_views=np.max(maxima, axis=0).tolist(),
                identical_step1_step2_views=int(identical[0]), identical_step2_step3_views=int(identical[1]))
        directory = ROOT/'outputs/lree_1ev_10k'/name/'lree_1ev_prog'
        differences, monotone = [], []
        for p in (directory/'test_renders').glob('*_hdr.npy'):
            a, b = np.load(p), np.load(directory/'infer4_renders'/p.name)
            differences.append(dict(view=p.name, max_abs=float(np.abs(b-a).max()),
                                    changed_rgb_values=int((a != b).sum())))
            stem = p.name[:-8]
            masks = [np.load(directory/'test_renders'/f'{stem}_step{k}_mask.npy') for k in (1, 2, 3)]
            monotone.append(all((b <= a+1e-7).all() for a, b in zip(masks, masks[1:])))
        assert len(differences) == 5 and all(monotone)
        audit[name]['k3_k4_hdr_difference'] = differences
        audit[name]['normalized_masks_monotonically_nonincreasing'] = True
        e1 = next(r for r in results['rows'] if r['scene'] == name and r['label'] == 'E1')
        e3 = next(r for r in results['rows'] if r['scene'] == name and r['label'] == 'E3')
        audit[name]['ldr_comparison'] = dict(
            e3_minus_e1_stage1_psnr=e3['stage1_psnr']-e1['stage1_psnr'],
            e3_minus_e1_final_psnr=e3['mean_psnr_linear']-e1['mean_psnr_linear'],
            e1_minus_e3_stage2_degradation=e1['stage2_psnr_degradation']-e3['stage2_psnr_degradation'])
    (OUT/'prior_target_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    report_path = ROOT/'LREE_1EV_RESULTS.md'
    text = report_path.read_text().split('\n## 补充机制诊断')[0]
    text = text.replace('会使 Stage 1 基础模型略有差异', '会使 Stage 1 基础模型存在差异')
    text += '\n## 补充机制诊断\n\n'
    text += ('严格按方案公式，`I_norm^(k) / I_norm^(k-1) = exp(delta_g^(k) × M^(k-1)) / 2 ≤ 1`'
             '（正辐射值处）。因此固定降一档会令归一化图像及软掩码随步数单调不增；'
             '当实际曝光增益不足一档时，较暗的归一化状态不能通过后续同一规则重新变亮。'
             '两场景 E3 的五个留出视角均核实了 mask 逐步不增。这个公式解释了后续步与外推步容易衰减的机制，'
             '不构成对其他归一化规则的实验结论。\n\n')
    for name in ('chair_exp4', 'bear_exp4'):
        result = audit[name]['ev1_progressive']
        text += (f"- {name}：曝光对齐后的最终教师最高值为 {result['step_maxima_across_views'][2]:.6f}；"
                 f"30 个训练视角中，有 {result['identical_step2_step3_views']} 个视角的 E3 第二/三步目标逐元素一致。")
        changed = sum(v['changed_rgb_values'] for v in audit[name]['k3_k4_hdr_difference'])
        largest = max(v['max_abs'] for v in audit[name]['k3_k4_hdr_difference'])
        text += f' K=3→4 的五视角 HDR 共改变 {changed} 个 RGB 元素，最大绝对变化 {largest:.3e}。\n'
    text += ('\nbear 的最终教师低于 4，因此 `clamp(T_final,0,4)` 与 `clamp(T_final,0,8)` 完全相同。'
             '指定的 `ev1_progressive` 封顶方式无法在该教师缓存上消除第三步监督平台，'
             '不能据此将空步问题视为已解决。实现保留了原方案的目标构造与物理约束。'
             '\n\nStage 1 差异也限制了架构归因：\n\n')
    for name in ('chair_exp4', 'bear_exp4'):
        comparison = audit[name]['ldr_comparison']
        text += (f"- {name}：E3−E1 最终 LDR 差 {comparison['e3_minus_e1_final_psnr']:+.4f} dB，"
                 f"其中 Stage 1 已存在 {comparison['e3_minus_e1_stage1_psnr']:+.4f} dB 差异，"
                 f"Stage 2 退化差贡献 {comparison['e1_minus_e3_stage2_degradation']:+.4f} dB。\n")
    text += ('\n尤其 bear 的最终 LDR 优势主要来自冻结前的基础模型差异，不能全部归因于 LREE。'
             '\n\n[逐视角与教师目标诊断](outputs/lree_1ev_report/prior_target_audit.json)；'
             '复现补充分析：`OMP_NUM_THREADS=2 /home/intern/miniconda3/envs/instanthdr/bin/python scripts/analyze_lree_1ev.py`。\n')
    report_path.write_text(text)
    commands = OUT/'commands.sh'
    command = 'OMP_NUM_THREADS=2 '+shlex.join([sys.executable, 'scripts/analyze_lree_1ev.py'])
    existing = commands.read_text()
    if command not in existing:
        commands.write_text(existing+command+'\n')
    (OUT/'analysis_manifest.json').write_text(json.dumps(dict(
        analyzed=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
        source_sha256={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))},
        experiment_results_sha256=digest(OUT/'results.json'),
        teacher_diagnostics_sha256=digest(OUT/'prior_target_audit.json'), report_sha256=digest(report_path)), indent=2)+'\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
