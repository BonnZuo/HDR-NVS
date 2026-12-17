"""Export official RecurrentHDR stage outputs exclusively for training views."""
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


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--recurrent-root', default='/home/intern/RecurrentHDR')
    p.add_argument('--weights', default='/home/intern/RecurrentHDR/reproduction/checkpoints/model_weights.pth')
    p.add_argument('--max-dimension', type=int, default=256)
    p.add_argument('--inference-size', type=int, default=512)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--image-glob', default='*_3.png')
    p.add_argument('--eval-every', type=int, default=8)
    p.add_argument('--color-space', choices=['srgb', 'linear'], default='srgb')
    p.add_argument('--white-background', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.steps < 1 or args.inference_size < 32:
        p.error('Invalid steps or inference size')
    dest = Path(args.output)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'Refusing to overwrite prior directory {dest}')
    sys.path.insert(0, str(Path(args.recurrent_root).resolve()))
    from src.model.midas_net_full import MidasNet
    from inference import recurrent_inference
    generator = MidasNet(in_c=6, out_c=3, last_residual=True)
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    generator.load_state_dict({k[len('generator.'):]: v for k, v in state.items() if k.startswith('generator.')}, strict=True)
    generator = generator.cuda().eval().requires_grad_(False)
    del state
    scene = SceneDataset(args.source, args.max_dimension, args.image_glob, args.color_space,
                         args.white_background, args.eval_every, args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dict(config=vars(args), weights_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
                    heldout_excluded=[v.camera.name for v in scene.test], views={},
                    protocol='Official scale-restored blended intermediates; force_steps=True for exactly K teacher stages')
    for i, obs in enumerate(scene.train):
        ldr = scene.target(obs, 'cpu')[0].permute(1, 2, 0).numpy().copy()
        torch.manual_seed(args.seed+i)
        torch.cuda.manual_seed_all(args.seed+i)
        result = (recurrent_inference(generator, ldr, steps=args.steps, inference_size=args.inference_size, force_steps=True)
                  if ldr.max() > 1e-8 else dict(intermediates=[], executions=0))
        stages = result['intermediates']
        directory = dest/Path(obs.camera.name).stem
        directory.mkdir()
        hashes, maxima = [], []
        for t in range(args.steps):
            stage = np.asarray(stages[min(t, len(stages)-1)] if stages else ldr, dtype=np.float32)
            if stage.shape != ldr.shape or not np.isfinite(stage).all() or (stage < 0).any():
                raise ValueError(f'Invalid teacher stage: {obs.camera.name}/{t+1}')
            path = directory/f'step_{t+1}.npy'
            np.save(path, stage)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            maxima.append(float(stage.max()))
        manifest['views'][obs.camera.name] = dict(executions=result['executions'], step_max=maxima, sha256=hashes)
        print(json.dumps(dict(view=obs.camera.name, **manifest['views'][obs.camera.name])), flush=True)
    if any((dest/Path(v.camera.name).stem).exists() for v in scene.test):
        raise AssertionError('Held-out prior leakage')
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
