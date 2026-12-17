"""Render an interpolated path and compute depth-warped temporal discrepancy."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import torch
import torch.nn.functional as F
from hdr_nvs.camera import Camera
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset,linear_to_srgb
from hdr_nvs.renderer import render


def warp_error(a,b,camera_a,camera_b):
    h,w=camera_a.height,camera_a.width;device=a['ldr'].device
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    pixels=torch.stack((x+0.5,y+0.5,torch.ones_like(x)),dim=-1).float()
    ca=camera_a.to(device);cb=camera_b.to(device)
    xyz=(pixels@torch.linalg.inv(ca.intrinsics).T)*a['depth'][0,0,:,:,None]
    c2w=torch.linalg.inv(ca.world_to_camera)
    world=xyz@c2w[:3,:3].T+c2w[:3,3]
    nextxyz=world@cb.world_to_camera[:3,:3].T+cb.world_to_camera[:3,3]
    proj=nextxyz@cb.intrinsics.T
    xy=proj[...,:2]/proj[...,2:].clamp_min(1e-6)
    grid=torch.stack((2*xy[...,0]/w-1,2*xy[...,1]/h-1),dim=-1)[None]
    sampled=F.grid_sample(b['ldr'],grid,align_corners=False)
    depth=F.grid_sample(b['depth'],grid,align_corners=False)[0,0]
    alpha=F.grid_sample(b['alpha'],grid,align_corners=False)[0,0]
    valid=(a['alpha'][0,0]>.5)&(alpha>.5)&(nextxyz[...,2]>0)&((depth-nextxyz[...,2]).abs()<nextxyz[...,2].abs()*.05)
    valid &= (xy[...,0]>=0)&(xy[...,0]<w)&(xy[...,1]>=0)&(xy[...,1]<h)
    if valid.sum()==0:return None,0
    diff=(a['ldr']-sampled).abs().mean(1)[0]
    return float(diff[valid].mean()),int(valid.sum())


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--frames',type=int,default=48);p.add_argument('--size',type=int,default=256)
    args=p.parse_args()
    model,decoder,_,saved=load_checkpoint(args.checkpoint)
    c=saved['config'];scene=SceneDataset(c['source'],args.size,c['image_glob'],c['color_space'],c['white_background'],c['eval_every'],c['seed'],c['initial_points'])
    first=scene.test[0].camera
    candidates=[v.camera for v in scene.test[1:] if v.camera.width==first.width and v.camera.height==first.height]
    if not candidates: raise ValueError('At least two same-size test cameras are required')
    second=min(candidates,key=lambda x:float((x.center-first.center).norm()))
    m1,m2=torch.linalg.inv(first.world_to_camera).numpy(),torch.linalg.inv(second.world_to_camera).numpy()
    interpolate=Slerp([0,1],Rotation.from_matrix(np.stack([m1[:3,:3],m2[:3,:3]])))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    video=cv2.VideoWriter(str(out/'trajectory.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(first.width,first.height))
    if not video.isOpened(): raise RuntimeError('Could not open MP4 encoder')
    rows=[];path_cameras=[];previous=None;previous_camera=None
    for i in range(args.frames):
        t=i/max(args.frames-1,1)
        c2w=np.eye(4,dtype=np.float32);c2w[:3,:3]=interpolate([t]).as_matrix()[0]
        c2w[:3,3]=(1-t)*m1[:3,3]+t*m2[:3,3]
        k=first.intrinsics*(1-t)+second.intrinsics*t
        camera=Camera(torch.from_numpy(np.linalg.inv(c2w)),k,first.width,first.height,f'frame_{i:04}')
        path_cameras.append(dict(name=camera.name, width=camera.width, height=camera.height,
                                 intrinsics=camera.intrinsics.tolist(), world_to_camera=camera.world_to_camera.tolist()))
        pred=render(camera,model,decoder,[1,1,1] if c['white_background'] else [0,0,0],
                    with_depth=True,enable_specular=saved['step']>c.get('stage1_steps',0))
        rgb=linear_to_srgb(pred['hdr']/(1+pred['hdr']))[0].permute(1,2,0).clamp(0,1).mul(255).byte().cpu().numpy()
        video.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if previous is not None:
            error,n=warp_error(previous,pred,previous_camera,camera)
            rows.append({'frame':i,'warp_l1_linear_ldr':error,'valid_pixels':n})
        previous,previous_camera=pred,camera
    video.release()
    (out/'novel_cameras.json').write_text(json.dumps(path_cameras,indent=2)+'\n')
    usable=[x['warp_l1_linear_ldr'] for x in rows if x['warp_l1_linear_ldr'] is not None]
    summary={'frames':args.frames,'camera_start':first.name,'camera_end':second.name,
             'mean_warp_l1_linear_ldr':float(np.mean(usable)) if usable else None,'per_pair':rows,
             'interpretation':'Expected-depth warp on overlapping visible surfaces; includes legitimate view-dependent reflections and motion error; not a flicker ground-truth metric.'}
    (out/'temporal_metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='per_pair'},indent=2))

if __name__=='__main__':main()
