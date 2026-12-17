"""Measure conditional VAE train-view posterior versus inference-prior gap."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset
from hdr_nvs.phase2 import PseudoHDR
from hdr_nvs.renderer import render

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--views',type=int,default=10);args=p.parse_args()
    model,decoder,_,saved=load_checkpoint(args.checkpoint);c=saved['config']
    if c['decoder'] not in ('vae','cvae'):raise ValueError('Expected VAE checkpoint')
    scene=SceneDataset(c['source'],c['max_dimension'],c['image_glob'],c['color_space'],c['white_background'],c['eval_every'],c['seed'],c['initial_points'])
    pseudo=PseudoHDR(c['pseudo_dir'],scene,c);bg=[1,1,1] if c['white_background'] else [0,0,0]
    records=[]
    for i,v in enumerate(scene.train[:args.views]):
        target=scene.target(v);pseudotarget=pseudo.get(v,target.device)
        torch.manual_seed(i)
        posterior=render(v.camera,model,decoder,bg,posterior_target=pseudotarget)
        kl=float(decoder.kl_loss)
        prior=render(v.camera,model,decoder,bg)
        def psnr(x,y):return float(-10*torch.log10((x-y).square().mean().clamp_min(1e-12)))
        records.append({'view':v.camera.name,'posterior_ldr_psnr':psnr(posterior['ldr'],target),
                        'inference_prior_ldr_psnr':psnr(prior['ldr'],target),'kl':kl})
    output={'views':len(records),'mean_posterior_ldr_psnr':float(np.mean([x['posterior_ldr_psnr'] for x in records])),
            'mean_inference_prior_ldr_psnr':float(np.mean([x['inference_prior_ldr_psnr'] for x in records])),
            'mean_kl':float(np.mean([x['kl'] for x in records])),
            'note':'Posterior uses pseudo HDR from the same training image and is not a deployable test-time metric.',
            'per_view':records}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
