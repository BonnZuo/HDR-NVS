"""Compile measured Tier 1 results and fixed-exposure figures."""
import json
import math
from datetime import datetime
import subprocess
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, align_hdr_scale, linear_to_srgb
from hdr_nvs.metrics import load_hdr_reference

ROOT = Path('outputs/baseline_compare_15k')
OUT = Path('outputs/baseline_compare_15k_report')
METHODS = [('vanilla_3dgs','Vanilla 3DGS'), ('offline_2d_to_3d','2D-to-3D (Offline)'),
 ('postproc_3d_to_2d','3D-to-2D (Post-Proc)'), ('dual_sh_gain','Dual-SH (PriorGS-style)'),
 ('ours_lree_1ev','Ours (LREE +1 EV)')]
FIELDS = [('mean_psnr_linear','LDR PSNR',True),('mean_ssim_linear','LDR SSIM',True),
 ('mean_lpips_linear','LDR LPIPS',False),('mean_near_saturated_mse','Near-sat MSE',False),
 ('mean_hdr_mu_psnr','HDR μ PSNR',True),('mean_hdr_mu_ssim','HDR μ SSIM',True),
 ('mean_hdr_mu_lpips','HDR μ LPIPS',False),('mean_hdr_log_psnr','Log-HDR PSNR',True),
 ('mean_hdr_log_psnr_saturated','Sat Log-HDR PSNR',True),('warp_l1','Depth-Warp L1',False),
 ('flicker','Temporal Flicker',False),('fps','FPS',True),('memory','Memory GiB',False),
 ('train_seconds','Train s',False),('parameters','Params M',False)]


def fmt(value):
 return f'{value:.8f}' if 0 < abs(value) < .01 else f'{value:.4f}'


def main():
 OUT.mkdir(parents=True, exist_ok=True)
 results = {}
 os.environ.setdefault('RHDR_SKIP_BACKBONE_PRETRAINING', '1')
 sys.path.insert(0, '/home/intern/RecurrentHDR')
 sys.path.append('/home/intern/RecurrentHDR/.venv/lib/python3.10/site-packages')
 from src.model.midas_net_full import MidasNet
 recurrent = MidasNet(in_c=6, out_c=3, last_residual=True)
 recurrent_params = sum(p.numel() for p in recurrent.parameters())/1e6
 del recurrent
 for scene_name in ('chair_exp4','bear_exp4'):
  results[scene_name] = {}
  temporal = json.loads((OUT/f'trajectory_metrics_{scene_name}.json').read_text())['methods']
  for slug, name in METHODS:
   metrics = json.loads((ROOT/scene_name/slug/'test_renders/metrics.json').read_text())
   ck_slug = 'vanilla_3dgs' if slug == 'postproc_3d_to_2d' else slug
   model, decoder, _, saved = load_checkpoint(ROOT/scene_name/ck_slug/'checkpoint_015000.pt', device='cpu')
   params = sum(p.numel() for p in model.parameters())
   if slug == 'ours_lree_1ev': params += sum(p.numel() for p in decoder.parameters())
   params = params/1e6+(recurrent_params if slug == 'postproc_3d_to_2d' else 0)
   log = ROOT/f'{scene_name}_{"ours" if ck_slug == "ours_lree_1ev" else ck_slug}.log'
   birth = subprocess.check_output(['stat', '-c', '%w', str(log)], text=True).strip()
   start = datetime.strptime(birth[:26]+birth[-5:], '%Y-%m-%d %H:%M:%S.%f%z').timestamp()
   train = (ROOT/scene_name/ck_slug/'point_cloud.ply').stat().st_mtime-start
   results[scene_name][name] = {**metrics, **temporal[name], 'fps':metrics['inference_benchmark']['fps'],
     'memory':metrics['inference_benchmark']['peak_allocated_gib'], 'train_seconds':train, 'parameters':params}
  config = json.loads((ROOT/scene_name/'vanilla_3dgs/config.json').read_text())
  scene = SceneDataset(config['source'], 400, config['image_glob'],config['color_space'],config['white_background'],config['eval_every'],config['seed'],config['initial_points'])
  targets = [scene.target(obs, 'cpu') for obs in scene.test]
  i = max(range(len(targets)), key=lambda j: float((targets[j]>=.985).any(1).float().mean()))
  target = targets[i]
  reference = load_hdr_reference(Path(config['source'])/'exr', scene.test[i].camera.name, target.shape[-2:], 'cpu')
  data = [reference]
  for slug, name in METHODS:
   path = sorted((ROOT/scene_name/slug/'test_renders').glob(f'{i:04d}_*_hdr.npy'))
   if len(path) != 1: raise ValueError(f'Expected one HDR image for {scene_name} {name}')
   pred = torch.from_numpy(np.load(path[0])).permute(2,0,1)[None]
   data.append(align_hdr_scale(pred,reference,target)[0])
  sat = (target[0]>=.985).any(0).numpy()
  h,w = sat.shape; crop = min(96,h,w)
  import cv2
  scores = cv2.boxFilter(sat.astype(np.float32), -1, (crop,crop), normalize=False)
  cy,cx = np.unravel_index(scores.argmax(), scores.shape)
  y,x = max(0,min(h-crop,int(cy)-crop//2)),max(0,min(w-crop,int(cx)-crop//2))
  fig, axes = plt.subplots(3,6,figsize=(20,10), squeeze=False)
  for row,ev in enumerate((-2,0,2)):
   for col,image in enumerate(data):
    value = image.clamp_min(0)*(2.**ev)
    mapped = linear_to_srgb(value/(1+value))[0].permute(1,2,0).clamp(0,1).numpy()
    ax = axes[row,col]; ax.imshow(mapped); ax.axis('off')
    if row == 0: ax.set_title((['GT EXR']+[n for _,n in METHODS])[col],fontsize=9)
    if col == 0: ax.text(.02,.96,f'{ev:+d} EV',transform=ax.transAxes,color='white',va='top',bbox={'facecolor':'black','alpha':.6})
    ax.add_patch(Rectangle((x,y),crop,crop,fill=False,edgecolor='yellow',linewidth=1.3))
    inset=ax.inset_axes([.62,.02,.36,.36]);inset.imshow(mapped[y:y+crop,x:x+crop]);inset.set_xticks([]);inset.set_yticks([])
    for spine in inset.spines.values(): spine.set_color('yellow')
  fig.suptitle(f'{scene_name}: {scene.test[i].camera.name}; fixed Reinhard mapping',fontsize=14)
  fig.tight_layout();fig.savefig(OUT/f'multi_ev_comparison_{scene_name}.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(2,5,figsize=(28,12))
 plots=[('mean_psnr_linear','LDR PSNR'),('mean_hdr_mu_psnr','HDR μ-law PSNR'),('mean_hdr_log_psnr_saturated','Saturated Log-HDR PSNR'),('warp_l1','HDR Depth-Warp L1'),('fps','Inference FPS')]
 colors=plt.get_cmap('tab10').colors
 for row, scene in enumerate(results):
  for col,(key,title) in enumerate(plots):
   ax=axes[row,col];ax.bar(range(5),[results[scene][name][key] for _,name in METHODS],color=colors[:5]);ax.set_title(title);ax.set_xticks(range(5), [name for _,name in METHODS], rotation=70, ha='right', fontsize=7);ax.set_ylabel(scene)
 fig.legend([plt.Rectangle((0,0),1,1,color=colors[i]) for i in range(5)],[n for _,n in METHODS],loc='lower center',ncol=3)
 fig.tight_layout(rect=(0,.07,1,1));fig.savefig(OUT/'metric_comparison.png',dpi=180);plt.close(fig)
 (OUT/'all_metrics.json').write_text(json.dumps(results,indent=2)+'\n')
 lines=['# Tier 1：400×400、15k 步对比结果','', '两场景各 30 个训练视角、5 个留出视角；seed=0。训练未读取 EXR。LPIPS 使用 AlexNet；HDR 与 GT 在未饱和区对齐。后处理 FPS 包含光栅化、RecurrentHDR 三步前向与曝光对齐。', '', '轨迹采用距离最近的两个留出相机、96 帧和 24 FPS。所有方法共用 Vanilla 3DGS 的深度重投影有效掩码；Temporal Flicker 定义为相邻帧对齐后 log-HDR 有符号残差的空间均值绝对值（逐通道平均），并非真实视频闪烁标注。', '', '参数量统计有效推理参数；后处理方法包含 RecurrentHDR，训练时间复用 Vanilla 3DGS。训练总耗时按训练日志创建至最终 PLY 文件最后写入的墙钟时间估算，包含进程启动和检查点/PLY 写入；部分训练期间运行了测试与短程验证，可能受 GPU 争用影响。HDR 饱和区沿用现有评测的像素任一通道阈值（输入 sRGB 0.95 转为线性值）。原生基线为兼容现有检查点格式保留了未使用的解码器容器；训练和推理都不调用该解码器，参数量与推理显存不包含它。', '']
 for scene in results:
  lines += [f'## {scene}', '', '| 方法 | '+' | '.join(label for _,label,_ in FIELDS)+' |', '|---|'+'---:|'*len(FIELDS)]
  for _, name in METHODS:
   values=[results[scene][name].get(k) for k,_,_ in FIELDS]
   lines.append('| '+name+' | '+' | '.join('—' if v is None else fmt(v) for v in values)+' |')
  lines += ['',f'![多档重曝光](outputs/baseline_compare_15k_report/multi_ev_comparison_{scene}.png)',f'[96 帧轨迹](outputs/baseline_compare_15k_report/trajectory_compare_{scene}.mp4)','']
 lines += ['![核心指标](outputs/baseline_compare_15k_report/metric_comparison.png)', '', '## LaTeX 主表', '', '以下需使用 `\\usepackage{booktabs}`，粗体为最优、下划线为次优。', '', '```latex', r'\begin{table*}[t]', r'\centering', r'\small', r'\begin{tabular}{llrrrrrr}', r'\toprule', r'Scene & Method & LDR PSNR $\uparrow$ & HDR $\mu$ PSNR $\uparrow$ & Sat. Log PSNR $\uparrow$ & Warp L1 $\downarrow$ & Flicker $\downarrow$ & FPS $\uparrow$ \\', r'\midrule']
 keys=[('mean_psnr_linear',True),('mean_hdr_mu_psnr',True),('mean_hdr_log_psnr_saturated',True),('warp_l1',False),('flicker',False),('fps',True)]
 for scene, data in results.items():
  ranks={k: sorted([data[n][k] for _,n in METHODS],reverse=up) for k,up in keys}
  for idx,(_,name) in enumerate(METHODS):
   values=[]
   for key,_ in keys:
    v=data[name][key]; text=fmt(v)
    if v==ranks[key][0]: text=r'\textbf{'+text+'}'
    elif v==ranks[key][1]: text=r'\underline{'+text+'}'
    values.append(text)
   lines.append(('\\texttt{'+scene.replace('_',r'\_')+'}' if idx==0 else '')+' & '+name+' & '+' & '.join(values)+r' \\')
  lines.append(r'\midrule')
 lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Tier 1 baseline comparison at 400$\times$400 and 15k steps.}',r'\end{table*}','```','']
 Path('BASELINE_COMPARE_15K_RESULTS.md').write_text('\n'.join(lines))

if __name__=='__main__': main()
