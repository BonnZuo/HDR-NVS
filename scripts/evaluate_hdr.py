"""Evaluate held-out HDR against paired EXRs with a fixed, stated protocol."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, srgb_to_linear
from hdr_nvs.losses import ssim
from hdr_nvs.renderer import render


def reference(scene, obs):
    stem=Path(obs.camera.name).stem.rsplit('_',1)[0]
    path=scene.root/'exr'/f'{stem}.exr'
    array=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if array is None or array.ndim != 3 or array.shape[-1]<3:
        raise ValueError(f'Cannot read HDR reference {path}')
    array=np.ascontiguousarray(array[:,:,:3][:,:,::-1])
    if not np.isfinite(array).all() or (array<0).any():
        raise ValueError(f'Invalid reference: {path}')
    t=torch.from_numpy(array).permute(2,0,1)[None].float()
    if t.shape[-2:] != (obs.camera.height,obs.camera.width):
        t=F.interpolate(t,(obs.camera.height,obs.camera.width),mode='area')
    return t


def estimate_reference_scale(scene):
    # One global, training-view-derived scale; never optimize against test EXRs.
    ratios=[]
    for obs in scene.train:
        gt=reference(scene,obs)[:,:,::8,::8]
        target=scene.target(obs,'cpu')[:,:,::8,::8]
        valid=(target>0.03)&(target<0.7)&(gt>1e-5)
        r=(target[valid]/gt[valid]).numpy()
        if r.size:
            ratios.append(r)
    if not ratios:
        raise ValueError('No usable unsaturated training pixels for scale calibration')
    return float(np.median(np.concatenate(ratios)))


def mu_map(x, peak, mu):
    return torch.log1p(mu*x.clamp_min(0)/peak)/np.log1p(mu)


def psnr(x,y,mask=None):
    err=(x-y).square()
    if mask is not None:
        denom=mask.sum()*x.shape[1]
        if not denom.item():
            return None
        mse=(err*mask).sum()/denom
    else:
        mse=err.mean()
    return float(-10*torch.log10(mse.clamp_min(1e-12)))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--peak',type=float,default=512.)
    p.add_argument('--mu',type=float,default=5000.)
    p.add_argument('--nominal-exposure',type=float,default=8.)
    p.add_argument('--reference-scale',type=float,help='Fixed global GT scaling; if omitted, fit from unsaturated TRAIN views')
    p.add_argument('--max-dimension',type=int,help='Optional evaluation resolution, e.g. 256')
    p.add_argument('--pred-dir',help='Optional HxWx3 float32 .npy predictions keyed by image stem')
    p.add_argument('--resize-predictions',action='store_true',help='Area-downsample HDR and clipped LDR predictions separately')
    args=p.parse_args()
    if min(args.peak,args.mu,args.nominal_exposure)<=0:
        p.error('peak, mu and nominal exposure must be positive')
    model,decoder,_,saved=load_checkpoint(args.checkpoint)
    config=saved['config']
    scene=SceneDataset(config['source'],args.max_dimension or config['max_dimension'],config['image_glob'],
                       config['color_space'],config['white_background'],config['eval_every'],config['seed'],config['initial_points'])
    scale=args.reference_scale if args.reference_scale is not None else estimate_reference_scale(scene)
    if scale<=0: raise ValueError('reference scale must be positive')
    threshold=config['saturation_threshold']
    if config['color_space']=='srgb': threshold=srgb_to_linear(torch.tensor(threshold)).item()
    background=[1,1,1] if config['white_background'] else [0,0,0]
    rows=[]
    for obs in scene.test:
        target=scene.target(obs)
        ref=reference(scene,obs).cuda()
        if args.pred_dir:
            array=np.load(Path(args.pred_dir)/(Path(obs.camera.name).stem+'.npy'),allow_pickle=False)
            if array.ndim!=3 or array.shape[-1]!=3 or not np.isfinite(array).all() or array.min()<0:
                raise ValueError(f'Invalid native prediction for {obs.camera.name}')
            raw=torch.from_numpy(array).to(target.device).permute(2,0,1)[None].float()
            ldr=raw.clamp(0,1)
            if raw.shape[-2:] != target.shape[-2:]:
                if not args.resize_predictions or raw.shape[-2]<target.shape[-2] or raw.shape[-1]<target.shape[-1]:
                    raise ValueError(f'Prediction size mismatch for {obs.camera.name}')
                raw=F.interpolate(raw,target.shape[-2:],mode='area')
                ldr=F.interpolate(ldr,target.shape[-2:],mode='area')
            pred={'hdr':raw,'ldr':ldr}
        else:
            pred=render(obs.camera,model,decoder,background,
                        enable_specular=saved['step']>config.get('stage1_steps',0), sh_frame=config.get('sh_frame','world'))
        sat=(target.amax(1,keepdim=True)>threshold).float()
        truth=mu_map(ref*scale,args.peak,args.mu)
        nominal=mu_map(ref*args.nominal_exposure,args.peak,args.mu)
        guess=mu_map(pred['hdr'],args.peak,args.mu)
        row={'view':obs.camera.name, 'ldr_psnr_linear':psnr(pred['ldr'],target),
             'ldr_ssim_linear':float(ssim(pred['ldr'],target)),
             'hdr_mu_psnr_calibrated':psnr(guess,truth), 'hdr_mu_psnr_nominal':psnr(guess,nominal),
             'hdr_mu_psnr_calibrated_saturated':psnr(guess,truth,sat),
             'saturated_fraction':float(sat.mean()), 'pred_hdr_max':float(pred['hdr'].max()),
             'reference_hdr_max':float(ref.max())}
        rows.append(row)
    if not rows: raise ValueError('No held-out test views')
    means={f'mean_{k}':float(np.mean([r[k] for r in rows if r[k] is not None]))
           for k in ('ldr_psnr_linear','ldr_ssim_linear','hdr_mu_psnr_calibrated','hdr_mu_psnr_nominal','hdr_mu_psnr_calibrated_saturated')}
    report={'checkpoint':str(Path(args.checkpoint).resolve()),'step':saved['step'],
            'prediction_directory':str(Path(args.pred_dir).resolve()) if args.pred_dir else None,
            'prediction_area_downsampled':args.resize_predictions,
            'heldout_views':len(rows),'reference_calibration_scale':scale,
            'reference_nominal_exposure':args.nominal_exposure,'log_mu':args.mu,'fixed_peak':args.peak,
            'protocol':'log1p(mu*x/peak)/log1p(mu), PSNR peak=1, no clipping; scale fit to unsaturated train-view LDR/EXR',
            'hdr_vdp':'computed separately by evaluate_hdrvdp3.py under an explicit display assumption',
            **means,'per_view':rows}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
