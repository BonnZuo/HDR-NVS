"""Build compact, reproducible tables and diagnostic figures for Phase 2."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hdr_nvs.data import SceneDataset,linear_to_srgb,srgb_to_linear
from evaluate_hdr import reference


def read(path):return json.loads(Path(path).read_text())

def main():
 root=Path('outputs/phase2');figdir=root/'figures';figdir.mkdir(exist_ok=True)
 summary=read(root/'ablations/summary_hdrvdp.json')
 cvae=root/'ablations/cvae16_two_stage'
 cm=read(cvae/'hdr_metrics.json');cv=read(cvae/'hdrvdp3/metrics.json');records=[json.loads(x) for x in (cvae/'train_metrics.jsonl').read_text().splitlines()]
 summary.append({'name':'cvae16_two_stage','settings':{'latent':16,'decoder':'cvae','stage':200,'pseudo':.1,'lpips':.01,'cross':.05},
                 'training_loop_seconds':records[-1]['elapsed_seconds'],'peak_memory_gib':max(x['peak_memory_gib'] for x in records),
                 'mean_hdrvdp3_q_jod':cv['mean_q_jod'],**{k:v for k,v in cm.items() if k.startswith('mean_')}})
 for row in summary:
    log=root/'ablations'/row['name']/'train_metrics.jsonl'
    rows=[json.loads(x) for x in log.read_text().splitlines()]
    row['training_loop_seconds']=rows[-1]['elapsed_seconds']
    if 'training_wall_seconds' in row:row['total_train_and_eval_seconds']=row.pop('training_wall_seconds')
 (root/'ablations/complete_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 rows=[json.loads(x) for x in (root/'full_800/train_metrics.jsonl').read_text().splitlines()]
 fig,axes=plt.subplots(1,3,figsize=(12,3.2))
 axes[0].plot([r['step'] for r in rows],[r['reconstruction'] for r in rows]);axes[0].set(xlabel='Step',ylabel='Reconstruction loss')
 axes[1].plot([r['step'] for r in rows],[r['gaussians'] for r in rows]);axes[1].set(xlabel='Step',ylabel='Gaussian count')
 axes[2].semilogy([r['step'] for r in rows if r['latent_grad_norm']>0],[r['latent_grad_norm'] for r in rows if r['latent_grad_norm']>0]);axes[2].set(xlabel='Step',ylabel='Latent gradient norm')
 for ax in axes:ax.axvline(5000,color='tab:red',linestyle='--',alpha=.7);ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(figdir/'full_training.png',dpi=150);plt.close(fig)
 labels=[r['name'] for r in summary];x=np.arange(len(labels))
 fig,axes=plt.subplots(1,3,figsize=(14,4))
 for ax,key,title in [(axes[0],'mean_ldr_psnr_linear','LDR PSNR (dB)'),(axes[1],'mean_hdr_mu_psnr_calibrated_saturated','Saturated HDR μ-PSNR (dB)'),(axes[2],'mean_hdrvdp3_q_jod','HDR-VDP-3 Q_JOD')]:
    ax.bar(x,[r[key] for r in summary]);ax.set_title(title);ax.set_xticks(x,labels,rotation=70,ha='right',fontsize=7);ax.grid(axis='y',alpha=.2)
 fig.tight_layout();fig.savefig(figdir/'ablation_results.png',dpi=150);plt.close(fig)
 c=read(root/'full_800/config.json');scene=SceneDataset(c['source'],800,c['image_glob'],c['color_space'],c['white_background'],c['eval_every'],c['seed'],c['initial_points']);scale=read(root/'full_800/hdr_metrics_800.json')['reference_calibration_scale'];thr=srgb_to_linear(torch.tensor(c['saturation_threshold'])).item()
 names=[0,1];fig,axes=plt.subplots(len(names),4,figsize=(12,6));tail=[]
 def show(t):return linear_to_srgb(t).clamp(0,1)[0].permute(1,2,0).numpy()
 for j,idx in enumerate(names):
    v=scene.test[idx];target=scene.target(v,'cpu');ref=reference(scene,v)*scale
    hdr=torch.from_numpy(np.load(root/'full_800/native_800'/(Path(v.camera.name).stem+'.npy'))).permute(2,0,1)[None]
    pictures=[target,hdr.clamp(0,1),ref/(1+ref),hdr/(1+hdr)]
    for ax,img,title in zip(axes[j],pictures,['LDR target','LDR prediction','Reference HDR / (1+HDR)','Predicted HDR / (1+HDR)']):ax.imshow(show(img));ax.set_title(title if j==0 else '');ax.axis('off')
    axes[j,0].set_ylabel(v.camera.name)
    mask=(target.amax(1,keepdim=True)>thr).expand_as(ref)
    for label,t in [('reference',ref),('prediction',hdr)]:
      values=t[mask].numpy();tail.append({'view':v.camera.name,'type':label,'median':float(np.median(values)),'p95':float(np.percentile(values,95)),'p99':float(np.percentile(values,99)),'max':float(values.max())})
 fig.tight_layout();fig.savefig(figdir/'heldout_hdr_comparison.png',dpi=150);plt.close(fig)
 v=scene.test[0];stem=Path(v.camera.name).stem
 data=[scene.target(v,'cpu')]
 for d in ('full_800/native_800_1000','gaslight_result/native_800','full_800/native_800'):
    data.append(torch.from_numpy(np.load(root/d/(stem+'.npy'))).permute(2,0,1)[None].clamp(0,1))
 fig,axes=plt.subplots(1,4,figsize=(12,3.5))
 for ax,img,title in zip(axes,data,['Target','Ours 1k (stage 1)','GaSLight 1k','Ours 30k']):
    ax.imshow(show(img));ax.set_title(title);ax.axis('off')
 fig.tight_layout();fig.savefig(figdir/'baseline_comparison.png',dpi=150);plt.close(fig)
 (root/'full_800/highlight_statistics.json').write_text(json.dumps(tail,indent=2)+'\n')
 print(json.dumps({'highlights':tail,'variants':len(summary)},indent=2))

if __name__=='__main__':main()
