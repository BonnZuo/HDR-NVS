"""Render held-out COLMAP views with GaSLight's own rasterizer and fixed poses."""
import argparse,math,sys
from pathlib import Path
sys.path.insert(0,'/home/intern/gaslight/3DGS')
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from types import SimpleNamespace
from hdr_nvs.data import SceneDataset
from gaussiansplattingInstantSplat.scene.gaussian_model import GaussianModel
from gaussiansplattingInstantSplat.scene.cameras import Camera
from gaussiansplattingInstantSplat.gaussian_renderer import render
from gaussiansplattingInstantSplat.utils.poses_utils import get_tensor_from_camera

@torch.no_grad()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',default='/home/intern/HDR-GS/data_hdr/synthetic/dog')
 p.add_argument('--ply',default='outputs/phase2/gaslight_result/HDR/gaussians.ply')
 p.add_argument('--output',default='outputs/phase2/gaslight_result/native_800')
 p.add_argument('--size',type=int,default=800);p.add_argument('--include-train',action='store_true');args=p.parse_args()
 scene=SceneDataset(args.source,args.size,'*_3.png',eval_every=8)
 model=GaussianModel(3);model.load_ply(args.ply)
 pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,debug=False)
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 views=scene.test+(scene.train if args.include_train else [])
 for i,view in enumerate(views):
    c=view.camera;w2c=c.world_to_camera.numpy();k=c.intrinsics.numpy()
    native=Camera(i,w2c[:3,:3],w2c[:3,3],2*math.atan(c.width/(2*k[0,0])),2*math.atan(c.height/(2*k[1,1])),
                  torch.zeros(3,c.height,c.width),None,Path(c.name).stem,i)
    pose=get_tensor_from_camera(native.world_view_transform.T)
    image=render(native,model,pipe,torch.zeros(3,device='cuda'),pose)['render']
    array=image.permute(1,2,0).contiguous().cpu().numpy()
    if not np.isfinite(array).all():raise ValueError(f'Non-finite render {c.name}')
    np.save(out/(Path(c.name).stem+'.npy'),array)
    print(c.name,float(array.min()),float(array.max()),flush=True)

if __name__=='__main__':main()
