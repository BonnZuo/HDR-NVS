"""Audit final-output-only gradients at K=1,2,3 with the same trained weights."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, srgb_to_linear
from hdr_nvs.renderer import render


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    model, decoder, _, saved = load_checkpoint(args.checkpoint)
    c = saved['config']
    scene = SceneDataset(c['source'], c['max_dimension'], c['image_glob'], c['color_space'],
                         c['white_background'], c['eval_every'], c['seed'], c['initial_points'])
    threshold = c['saturation_threshold']
    if c['color_space'] == 'srgb':
        threshold = float(srgb_to_linear(torch.tensor(threshold)))
    observation = max(scene.test, key=lambda v: int((scene.target(v).amax(1) > threshold).sum()))
    rows = []
    for steps in range(1, decoder.config['steps']+1):
        model.zero_grad(set_to_none=True)
        decoder.zero_grad(set_to_none=True)
        decoder.steps = steps
        out = render(observation.camera, model, decoder, [1, 1, 1] if c['white_background'] else [0, 0, 0])
        out['base'].retain_grad()
        out['latent'].retain_grad()
        loss = torch.log1p(out['hdr_steps'][-1]).mean()
        loss.backward()
        gradients = {'base_rgb': out['base'].grad, 'rasterized_latent': out['latent'].grad}
        gradients.update({'gaussian.'+n: p.grad for n, p in model.named_parameters() if p.grad is not None})
        gradients.update({'decoder.'+n: p.grad for n, p in decoder.named_parameters()})
        row = dict(steps=steps, loss=float(loss), gradient_norms={})
        for name, grad in gradients.items():
            if grad is None or not torch.isfinite(grad).all() or not grad.norm() > 0:
                raise AssertionError(f'Missing/nonfinite/zero gradient: K={steps}, {name}')
            row['gradient_norms'][name] = float(grad.norm())
        rows.append(row)
    result = dict(view=observation.camera.name, loss='mean(log1p(final HDR)), no intermediate losses',
                  per_truncation=rows,
                  k3_over_k1={key: rows[-1]['gradient_norms'][key]/rows[0]['gradient_norms'][key]
                              for key in rows[0]['gradient_norms']})
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
