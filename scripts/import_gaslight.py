"""Convert a completed GaSLight PLY to an evaluation-only gsplat checkpoint."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from hdr_nvs import GaussianModel
from hdr_nvs.decoder import build_decoder
from hdr_nvs.checkpoint import save_checkpoint
from hdr_nvs.data import SceneDataset
from hdr_nvs.renderer import render

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--gaslight-dir',default='outputs/phase2/gaslight_result/HDR');p.add_argument('--reference-config',default='outputs/phase2/full_800/config.json');p.add_argument('--output',default='outputs/phase2/gaslight_result/evaluation_only.pt');args=p.parse_args()
 directory=Path(args.gaslight_dir);c=json.loads(Path(args.reference_config).read_text());model=GaussianModel(3,0);model.load_ply(directory/'gaussians.ply')
 decoder=build_decoder('cnn',latent_dim=0,hidden_dim=8).cuda();optimizer=torch.optim.Adam(decoder.parameters(),lr=.001)
 c.update(latent_dim=0,hidden_dim=8,decoder='cnn',stage1_steps=1001,decoder_lr=.001,sh_frame='camera')
 save_checkpoint(args.output,model,decoder,optimizer,1000,c)
 scene=SceneDataset(c['source'],800,c['image_glob'],c['color_space'],c['white_background'],c['eval_every'],c['seed'],c['initial_points'])
 poses=torch.load(directory/'optimized_poses.pt',map_location='cpu',weights_only=False);name=poses['image_names'][0]+'.png'
 view=next(v for v in scene.train if v.camera.name==name)
 pred=render(view.camera,model,decoder,[0,0,0],enable_specular=False,sh_frame='camera')
 actual=cv2.imread(str(directory/'rendered_ldr_0.exr'),cv2.IMREAD_UNCHANGED)
 actual=torch.from_numpy(np.ascontiguousarray(actual[:,:,:3][:,:,::-1])).cuda().permute(2,0,1)[None].float()
 m=(pred['alpha']>.95).expand_as(actual)
 err=(pred['hdr']-actual).abs();r={'matched_training_view':name,'opaque_fraction':float(m.float().mean()),'opaque_mae':float(err[m].mean()),'opaque_rmse':float(err[m].square().mean().sqrt()),'all_mae':float(err.mean()),'native_background':'random','rerender_background':'black'}
 (Path(args.output).parent/'native_renderer_comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))

if __name__=='__main__':main()
