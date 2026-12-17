"""Run official HDR-VDP-3 under an explicitly defined hypothetical HDR display."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.io import savemat,loadmat
import torch
import torch.nn.functional as F
from evaluate_hdr import reference,estimate_reference_scale
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset
from hdr_nvs.renderer import render


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--size',type=int,default=256);p.add_argument('--ppd',type=float,default=60.)
    p.add_argument('--pred-dir',help='Optional native HxWx3 float32 .npy predictions')
    p.add_argument('--resize-predictions',action='store_true',help='Area-downsample predictions before display mapping')
    p.add_argument('--white-nits',type=float,default=100.);p.add_argument('--peak-nits',type=float,default=1000.)
    p.add_argument('--black-nits',type=float,default=.01)
    p.add_argument('--toolbox',default='.envs/hdrvdp/toolbox/hdrvdp-3.0.7')
    p.add_argument('--octave-env',default='.envs/hdrvdp')
    p.add_argument('--conda',default='/home/intern/miniconda3/bin/conda')
    args=p.parse_args()
    if min(args.size,args.ppd,args.white_nits,args.peak_nits,args.black_nits)<=0:
        p.error('display parameters must be positive')
    model,decoder,_,saved=load_checkpoint(args.checkpoint);c=saved['config']
    scene=SceneDataset(c['source'],args.size,c['image_glob'],c['color_space'],c['white_background'],c['eval_every'],c['seed'],c['initial_points'])
    scale=estimate_reference_scale(scene); bg=[1,1,1] if c['white_background'] else [0,0,0]
    predictions=[];references=[];names=[]
    for view in scene.test:
        if args.pred_dir:
            a=np.load(Path(args.pred_dir)/(Path(view.camera.name).stem+'.npy'),allow_pickle=False)
            if a.ndim!=3 or a.shape[-1]!=3 or not np.isfinite(a).all() or a.min()<0:
                raise ValueError(f'Invalid native prediction for {view.camera.name}')
            image=torch.from_numpy(a).cuda().permute(2,0,1)[None].float()
            desired=(view.camera.height,view.camera.width)
            if image.shape[-2:]!=desired:
                if not args.resize_predictions or image.shape[-2]<desired[0] or image.shape[-1]<desired[1]:
                    raise ValueError(f'Prediction size mismatch for {view.camera.name}')
                image=F.interpolate(image,desired,mode='area')
        else:
            image=render(view.camera,model,decoder,bg,enable_specular=saved['step']>c.get('stage1_steps',0),sh_frame=c.get('sh_frame','world'))['hdr']
        ref=reference(scene,view).to(image.device)*scale
        def display(x):
            return (x.clamp_min(0)*args.white_nits).clamp(args.black_nits,args.peak_nits)[0].permute(1,2,0).cpu().numpy()
        predictions.append(display(image));references.append(display(ref));names.append(view.camera.name)
    dest=Path(args.output).resolve();dest.mkdir(parents=True,exist_ok=True)
    input_mat=dest/'input.mat'; output_mat=dest/'result.mat'
    savemat(input_mat,{'predictions':np.stack(predictions),'references':np.stack(references),'ppd':args.ppd})
    env=os.environ.copy();root=Path(args.octave_env).resolve()
    env.update(HDRVDP_PACKAGE_LIST=str(root/'octave_packages'),HDRVDP_TOOLBOX=str(Path(args.toolbox).resolve()),
               HDRVDP_INPUT=str(input_mat),HDRVDP_OUTPUT=str(output_mat),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    script=Path(__file__).with_name('run_hdrvdp3.m').resolve()
    command=[args.conda,'run','--no-capture-output','-p',str(root),'octave-cli','--quiet',str(script)]
    with (dest/'hdrvdp.log').open('w') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'HDR-VDP-3 failed; see {dest}/hdrvdp.log')
    result=loadmat(output_mat);q=result['quality_jod'].ravel(); raw=result['quality_q'].ravel()
    if len(q)!=len(names) or not np.isfinite(q).all(): raise ValueError('HDR-VDP returned invalid scores')
    report={'version':'HDR-VDP-3 3.0.7','task':'quality','checkpoint':str(Path(args.checkpoint).resolve()),
            'prediction_directory':str(Path(args.pred_dir).resolve()) if args.pred_dir else None,
            'prediction_area_downsampled':args.resize_predictions,
            'scene_scale_train_median':scale,'size':args.size,'ppd':args.ppd,'white_nits':args.white_nits,
            'peak_nits':args.peak_nits,'black_nits':args.black_nits,
            'mapping':'clip(relative RGB * white_nits, black_nits, peak_nits); reference scaled by training-view calibration',
            'note':'Hypothetical common display mapping; source EXRs are not photometrically calibrated.',
            'mean_q_jod':float(q.mean()),'per_view':[{'view':n,'q_jod':float(a),'q':float(b)} for n,a,b in zip(names,q,raw)]}
    (dest/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
