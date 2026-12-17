import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from hdr_nvs.checkpoint import load_checkpoint, save_checkpoint
from hdr_nvs.decoder import RecurrentLogEVDecoder
from hdr_nvs.losses import hdr_loss
from hdr_nvs.training import apply_decoder_warmup, decoder_enabled
from test_core import make_model, make_camera


ROOT = Path(__file__).resolve().parents[1]


class SoftMaskTests(unittest.TestCase):
    def test_threshold_sharpness_formula_and_checkpoint_round_trip(self):
        torch.manual_seed(22)
        decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.90, soft_mask_sharpness=40.)
        base = torch.tensor([.8, .89, .90, 1.]).reshape(1, 1, 1, 4).expand(1, 3, 3, 4)
        latent = torch.randn(1, 16, 3, 4)
        rays = torch.randn_like(base)
        out = decoder(base, latent, rays)
        torch.testing.assert_close(out['masks'][0], torch.sigmoid(40*(base[:, :1]-.90)))
        altered = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.85, soft_mask_sharpness=10.)
        altered.load_state_dict(decoder.state_dict())
        self.assertFalse(torch.equal(out['masks'][0], altered(base, latent, rays)['masks'][0]))
        default = RecurrentLogEVDecoder(hidden_dim=8)
        self.assertEqual(default.soft_mask_threshold, .89)
        self.assertEqual(default.soft_mask_sharpness, 40.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'new.pt'
            save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 2,
                            dict(soft_mask_threshold=.90, soft_mask_sharpness=40., decoder_warmup_steps=500))
            _, restored, _, saved = load_checkpoint(path, 'cpu')
            self.assertEqual(saved['config']['decoder_warmup_steps'], 500)
            torch.testing.assert_close(out['hdr'], restored(base, latent, rays)['hdr'], rtol=0, atol=0)
            for key in ('soft_mask_threshold', 'soft_mask_sharpness'):
                payload = torch.load(path, weights_only=False)
                payload['config'][key] += .01
                bad = Path(directory)/'bad.pt'
                torch.save(payload, bad)
                with self.assertRaisesRegex(ValueError, key):
                    load_checkpoint(bad, 'cpu')

    def test_legacy_checkpoint_keeps_old_mask_defaults_and_output(self):
        for legacy_threshold in (.85, .83):
            with self.subTest(threshold=legacy_threshold), tempfile.TemporaryDirectory() as directory:
                decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=legacy_threshold,
                                                soft_mask_sharpness=10.)
                path = Path(directory)/'legacy.pt'
                save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 1, {})
                payload = torch.load(path, weights_only=False)
                payload['config'] = {}
                for key in ('soft_mask_threshold', 'soft_mask_sharpness'):
                    del payload['decoder_config'][key]
                if legacy_threshold == .85:
                    del payload['decoder_config']['sat_threshold']
                torch.save(payload, path)
                _, restored, _, saved = load_checkpoint(path, 'cpu')
                self.assertEqual(restored.soft_mask_threshold, legacy_threshold)
                self.assertEqual(restored.soft_mask_sharpness, 10.)
                self.assertEqual(saved['config']['decoder_warmup_steps'], 0)
                base = torch.rand(1, 3, 5, 5)
                latent, rays = torch.randn(1, 16, 5, 5), torch.randn_like(base)
                torch.testing.assert_close(decoder(base, latent, rays)['hdr'],
                                           restored(base, latent, rays)['hdr'], rtol=0, atol=0)

    def test_reject_invalid_mask_parameters(self):
        for kwargs in (dict(soft_mask_threshold=float('nan')), dict(soft_mask_threshold=-.1),
                       dict(soft_mask_sharpness=0), dict(soft_mask_sharpness=float('inf'))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RecurrentLogEVDecoder(**kwargs)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class WarmupTests(unittest.TestCase):
    def test_freeze_with_adam_momentum_and_unfreeze(self):
        from hdr_nvs.renderer import render
        torch.manual_seed(23)
        model = make_model('cuda')
        decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.1).cuda()
        optimizer = torch.optim.Adam(decoder.parameters())
        camera = make_camera('cuda')
        target = torch.full((1, 3, 24, 24), .7, device='cuda')
        # Seed existing Adam moments to ensure freezing also prevents momentum updates.
        hdr_loss(render(camera, model, decoder), target)['total'].backward()
        model.optimizer.step()
        optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        latent_initial = model._specular_latents.detach().clone()
        decoder_initial = [p.detach().clone() for p in decoder.parameters()]
        latent_adam_step = model.optimizer.state[model._specular_latents]['step'].clone()
        decoder_adam_step = optimizer.state[decoder.head.weight]['step'].clone()
        for step in (1, 2):
            warming = apply_decoder_warmup(model, decoder, step, 2)
            self.assertTrue(warming)
            self.assertFalse(model._specular_latents.requires_grad)
            with patch.object(decoder, 'forward', side_effect=AssertionError('Decoder called during warmup')):
                out = render(camera, model, decoder, enable_specular=decoder_enabled(step, {'decoder_warmup_steps': 2}))
            self.assertNotIn('delta_ev_steps', out)
            self.assertNotIn('masks', out)
            torch.testing.assert_close(out['hdr'], out['base'], rtol=0, atol=0)
            losses = hdr_loss(out, target, regularize=not warming)
            self.assertNotIn('regularization', losses)
            self.assertIs(losses['total'], losses['reconstruction'])
            losses['total'].backward()
            self.assertIsNone(model._specular_latents.grad)
            self.assertTrue(all(p.grad is None for p in decoder.parameters()))
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            torch.testing.assert_close(latent_initial, model._specular_latents, rtol=0, atol=0)
            for expected, actual in zip(decoder_initial, decoder.parameters()):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertEqual(model.optimizer.state[model._specular_latents]['step'], latent_adam_step)
            self.assertEqual(optimizer.state[decoder.head.weight]['step'], decoder_adam_step)
        self.assertFalse(apply_decoder_warmup(model, decoder, 3, 2))
        out = render(camera, model, decoder)
        self.assertIn('delta_ev_steps', out)
        hdr_loss(out, target)['total'].backward()
        self.assertGreater(model._specular_latents.grad.norm().item(), 0)
        self.assertGreater(decoder.head.weight.grad.norm().item(), 0)
        model.optimizer.step()
        optimizer.step()
        self.assertFalse(torch.equal(latent_initial, model._specular_latents))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(decoder_initial, decoder.parameters())))

    def test_cli_warmup_resume_and_render_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root/'scene'
            scene.mkdir()
            Image.new('RGB', (24, 24), (160, 140, 100)).save(scene/'view.png')
            matrix = np.eye(4)
            matrix[2, 3] = 3
            (scene/'transforms_train.json').write_text(json.dumps(dict(camera_angle_x=.7, frames=[
                dict(file_path='./view.png', transform_matrix=matrix.tolist())])))
            common = [sys.executable, str(ROOT/'train.py'), '--source', str(scene), '--iterations', '3',
                      '--initial-points', '50', '--max-points', '60', '--max-dimension', '24',
                      '--save-every', '1', '--log-every', '1', '--densify-from', '100']
            env = dict(os.environ, OMP_NUM_THREADS='2')

            def run(command, ok=True):
                result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode == 0, ok, result.stdout+result.stderr)
                return result

            full, resumed = root/'full', root/'resumed'
            run(common+['--output', str(full), '--decoder-type', 'recurrent_logev',
                        '--decoder-hidden', '8', '--soft-mask-threshold', '.1',
                        '--soft-mask-sharpness', '40', '--decoder-warmup-steps', '2'])
            states = [torch.load(full/f'checkpoint_{step:06d}.pt', weights_only=False) for step in (1, 2, 3)]
            for key in states[0]['decoder']:
                torch.testing.assert_close(states[0]['decoder'][key], states[1]['decoder'][key], rtol=0, atol=0)
            self.assertEqual(states[1]['gaussians']['state_dict']['_specular_latents'].abs().sum(), 0)
            self.assertEqual(states[1]['decoder_optimizer']['state'], {})
            self.assertGreater(states[2]['gaussians']['state_dict']['_specular_latents'].norm(), 0)
            logs = [json.loads(x) for x in (full/'train_metrics.jsonl').read_text().splitlines()]
            self.assertNotIn('regularization', logs[1])
            self.assertEqual(logs[1]['latent_grad_norm'], 0)
            self.assertIn('regularization', logs[2])
            self.assertGreater(logs[2]['latent_grad_norm'], 0)
            # Architecture, new mask fields and warmup length all inherit from checkpoint.
            run(common+['--output', str(resumed), '--resume', str(full/'checkpoint_000001.pt')])
            config = json.loads((resumed/'config.json').read_text())
            self.assertEqual(config['decoder_warmup_steps'], 2)
            self.assertEqual(config['soft_mask_threshold'], .1)
            self.assertEqual(config['soft_mask_sharpness'], 40)
            resumed_state = torch.load(resumed/'checkpoint_000003.pt', weights_only=False)
            for key in states[2]['decoder']:
                torch.testing.assert_close(states[2]['decoder'][key], resumed_state['decoder'][key], rtol=0, atol=1e-7)
            bad = run(common+['--output', str(root/'bad'), '--resume', str(full/'checkpoint_000001.pt'),
                              '--decoder-warmup-steps', '0'], ok=False)
            self.assertIn('Resume configuration differs at decoder_warmup_steps', bad.stderr)
            bad = run(common+['--output', str(root/'badmask'), '--resume', str(full/'checkpoint_000001.pt'),
                              '--soft-mask-sharpness', '10'], ok=False)
            self.assertIn('Resume configuration differs at soft_mask_sharpness', bad.stderr)
            render = [sys.executable, str(ROOT/'render.py'), '--split', 'train', '--limit', '1']
            run(render+['--checkpoint', str(full/'checkpoint_000002.pt'), '--output', str(root/'warm_render')])
            self.assertFalse(list((root/'warm_render').glob('*_step*_ev.png')))
            run(render+['--checkpoint', str(full/'checkpoint_000003.pt'), '--output', str(root/'override_render'),
                        '--soft-mask-threshold', '.2', '--soft-mask-sharpness', '55'])
            metrics = json.loads((root/'override_render/metrics.json').read_text())
            self.assertEqual(metrics['decoder_config']['soft_mask_threshold'], .2)
            self.assertEqual(metrics['decoder_config']['soft_mask_sharpness'], 55)
            self.assertEqual(torch.load(full/'checkpoint_000003.pt', weights_only=False)['decoder_config']['soft_mask_threshold'], .1)


if __name__ == '__main__':
    unittest.main()
