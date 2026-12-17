"""Check old checkpoint renders and actual warmup checkpoint optimizer state."""
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset
from hdr_nvs.renderer import render


@torch.no_grad()
def main():
    result = dict(legacy_checkpoints=[], warmup_checkpoints=[])
    for name in ('pilot_A_cnn', 'pilot_C_rec3_logev'):
        path = ROOT/'outputs'/name
        model, decoder, _, saved = load_checkpoint(path/'checkpoint_003000.pt')
        c = saved['config']
        scene = SceneDataset(c['source'], c['max_dimension'], c['image_glob'], c['color_space'],
                             c['white_background'], c['eval_every'], c['seed'], c['initial_points'])
        errors = []
        for i, view in enumerate(scene.test):
            stem = f'{i:04d}_'+re.sub(r'[^\w.-]', '_', Path(view.camera.name).stem)
            out = render(view.camera, model, decoder, [1, 1, 1] if c['white_background'] else [0, 0, 0])
            old = np.load(path/'test_renders'/f'{stem}_hdr.npy')
            current = out['hdr'][0].permute(1, 2, 0).cpu().numpy()
            assert np.array_equal(old, current), f'Legacy render changed: {name}, {view.camera.name}'
            errors.append(float(np.max(np.abs(old-current))))
        result['legacy_checkpoints'].append(dict(name=name, max_absolute_errors=errors,
            soft_mask_threshold=c.get('soft_mask_threshold'), soft_mask_sharpness=c.get('soft_mask_sharpness'),
            decoder_warmup_steps=c['decoder_warmup_steps']))
    for name in ('pilot_C_fix_3k', 'pilot_C_fix_7k'):
        saved = torch.load(ROOT/'outputs'/name/'checkpoint_000500.pt', map_location='cpu', weights_only=False)
        assert saved['config']['decoder_warmup_steps'] == 500
        assert saved['gaussians']['state_dict']['_specular_latents'].count_nonzero() == 0
        assert not saved['decoder_optimizer']['state']
        opt = saved['gaussians']['optimizer']
        latent_group = next(g for g in opt['param_groups'] if g['name'] == 'specular_latents')
        assert all(p not in opt['state'] for p in latent_group['params'])
        result['warmup_checkpoints'].append(dict(name=name, step=500, latents_all_zero=True,
            decoder_adam_state_empty=True, latent_adam_state_empty=True))
    (ROOT/'outputs/recurrent_fix_report/compatibility_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
