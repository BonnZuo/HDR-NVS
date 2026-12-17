"""Generate train-view-only RecurrentHDR priors from a fixed-exposure scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('RHDR_SKIP_BACKBONE_PRETRAINING', '1')
import numpy as np
import torch
from hdr_nvs.data import SceneDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--recurrent-root', default='/home/intern/RecurrentHDR')
    p.add_argument('--weights', default='/home/intern/RecurrentHDR/reproduction/checkpoints/model_weights.pth')
    p.add_argument('--max-dimension', type=int, default=800)
    p.add_argument('--inference-size', type=int, default=512)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--image-glob', default='*')
    p.add_argument('--eval-every', type=int, default=8)
    p.add_argument('--color-space', choices=['srgb', 'linear'], default='srgb')
    p.add_argument('--seed', type=int, default=20261118)
    args = p.parse_args()
    if args.steps < 1 or args.inference_size < 32:
        p.error('steps must be positive and inference-size at least 32')
    root = Path(args.recurrent_root).resolve()
    sys.path.insert(0, str(root))
    from src.model.midas_net_full import MidasNet
    from inference import recurrent_inference
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    generator = MidasNet(in_c=6, out_c=3, last_residual=True)
    generator.load_state_dict({k[len('generator.'):]:v for k,v in state.items() if k.startswith('generator.')}, strict=True)
    generator = generator.cuda().eval().requires_grad_(False)
    del state
    scene = SceneDataset(args.source, args.max_dimension, args.image_glob, args.color_space,
                         eval_every=args.eval_every)
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
    manifest = {'generator':'RecurrentHDR', 'weights_sha256':sha, 'source':str(Path(args.source).resolve()),
                'steps_max':args.steps, 'inference_size':args.inference_size, 'max_dimension':args.max_dimension,
                'image_glob':args.image_glob, 'eval_every':args.eval_every, 'color_space':args.color_space,
                'seed':args.seed, 'views':{}}
    for index, obs in enumerate(scene.train):
        ldr = scene.target(obs, 'cpu')[0].permute(1,2,0).numpy().copy()
        torch.manual_seed(args.seed+index)
        torch.cuda.manual_seed_all(args.seed+index)
        if ldr.max() <= 1e-8:
            hdr, executions = ldr, 0
        else:
            result = recurrent_inference(generator, ldr, steps=args.steps, inference_size=args.inference_size)
            hdr, executions = result['hdr'], result['executions']
        hdr = np.asarray(hdr, dtype=np.float32)
        if not np.isfinite(hdr).all() or (hdr < 0).any() or hdr.shape != ldr.shape:
            raise ValueError(f'invalid HDR pseudo target for {obs.camera.name}')
        name = Path(obs.camera.name).stem+'.npy'
        np.save(dest/name, hdr)
        manifest['views'][obs.camera.name] = {'file':name, 'executions':executions, 'max':float(hdr.max())}
        print(json.dumps({'view':obs.camera.name, **manifest['views'][obs.camera.name]}), flush=True)
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

if __name__ == '__main__':
    main()
