import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hdr_nvs.checkpoint import load_checkpoint, save_checkpoint
from hdr_nvs.decoder import RecurrentLogEVDecoder
from hdr_nvs.training import (base_frozen_at, freeze_base_gaussians, update_training_learning_rates,
                              should_increase_sh)
from test_core import make_model, make_camera

ROOT = Path(__file__).resolve().parents[1]


def assert_nested_equal(test, first, second):
    if torch.is_tensor(first):
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(first.keys(), second.keys())
        for key in first:
            assert_nested_equal(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            assert_nested_equal(test, a, b)
    else:
        test.assertEqual(first, second)


class ChannelMaskTests(unittest.TestCase):
    def test_channel_mask_checkpoint_and_single_channel_gain(self):
        decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_mode='channel', soft_mask_threshold=.95)
        base = torch.tensor([.99, .2, .2]).reshape(1, 3, 1, 1).expand(1, 3, 5, 5).clone()
        latent, rays = torch.randn(1, 16, 5, 5), torch.randn_like(base)
        out = decoder(base, latent, rays)
        mask = out['masks'][0]
        self.assertEqual(mask.shape, base.shape)
        self.assertTrue((mask[:, 0] > .8).all())
        self.assertTrue((mask[:, 1:] < 1e-10).all())
        torch.testing.assert_close(out['hdr'][:, 1:], base[:, 1:], rtol=0, atol=0)
        self.assertGreater(float((out['hdr'][:, 0]-base[:, 0]).min()), 0.)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'channel.pt'
            save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 2, {})
            _, restored, _, saved = load_checkpoint(path, 'cpu')
            self.assertEqual(saved['config']['soft_mask_mode'], 'channel')
            torch.testing.assert_close(restored(base, latent, rays)['hdr'], out['hdr'], rtol=0, atol=0)
            saved['config']['soft_mask_mode'] = 'pixel_max'
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, 'soft_mask_mode'):
                load_checkpoint(path, 'cpu')
        with self.assertRaises(ValueError):
            RecurrentLogEVDecoder(soft_mask_mode='invalid')

    def test_missing_mode_and_boundary_use_legacy_defaults(self):
        decoder = RecurrentLogEVDecoder(hidden_dim=8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'old.pt'
            save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 2, {})
            payload = torch.load(path, weights_only=False)
            payload['config'].pop('soft_mask_mode')
            payload['config'].pop('freeze_base_after_step')
            payload['decoder_config'].pop('soft_mask_mode')
            torch.save(payload, path)
            _, loaded, _, saved = load_checkpoint(path, 'cpu')
            self.assertEqual(saved['config']['freeze_base_after_step'], 0)
            self.assertEqual(loaded.soft_mask_mode, 'pixel_max')
            args = torch.rand(1, 3, 5, 5), torch.rand(1, 16, 5, 5), torch.rand(1, 3, 5, 5)
            torch.testing.assert_close(loaded(*args)['hdr'], decoder(*args)['hdr'], rtol=0, atol=0)

    def test_remaining_1500_step_learning_rate_and_frozen_metadata(self):
        model = make_model(); model.optimization_config.max_steps = 7000
        decoder = RecurrentLogEVDecoder(hidden_dim=8)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=.001)
        config = dict(freeze_base_after_step=5500, decoder_warmup_steps=5500, decoder_lr=.001)
        self.assertFalse(base_frozen_at(5500, config))
        self.assertTrue(base_frozen_at(5501, config))
        update_training_learning_rates(model, optimizer, 5500, config)
        before = copy.deepcopy([g for g in model.optimizer.state_dict()['param_groups'] if g['name'] != 'specular_latents'])
        update_training_learning_rates(model, optimizer, 5501, config)
        latent_lr = next(g['lr'] for g in model.optimizer.param_groups if g['name'] == 'specular_latents')
        self.assertAlmostEqual(latent_lr, .01*.1**(1/1500), places=12)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], .001*.1**(1/1500), places=12)
        update_training_learning_rates(model, optimizer, 6250, config)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], .001*np.sqrt(.1), places=12)
        update_training_learning_rates(model, optimizer, 7000, config)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], .0001, places=12)
        self.assertAlmostEqual(next(g['lr'] for g in model.optimizer.param_groups if g['name'] == 'specular_latents'), .001, places=12)
        assert_nested_equal(self, before, [g for g in model.optimizer.state_dict()['param_groups'] if g['name'] != 'specular_latents'])
        model.active_sh_degree = 1
        self.assertTrue(should_increase_sh(3000, model, False, config))
        self.assertFalse(should_increase_sh(6000, model, True, config))
        self.assertFalse(should_increase_sh(3000, model, False, {}))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class AutoFreezeTests(unittest.TestCase):
    def test_adam_momentum_states_and_base_tensors_stay_frozen(self):
        from hdr_nvs.renderer import render
        model = make_model('cuda'); model.optimization_config.max_steps = 5
        decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.1, soft_mask_mode='channel').cuda()
        optimizer = torch.optim.Adam(decoder.parameters(), lr=.001)
        # Seed nonzero moments before the automatic freeze.
        render(make_camera('cuda'), model, decoder)['hdr'].mean().backward()
        model.optimizer.step(); optimizer.step()
        model.optimizer.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
        config = dict(freeze_base_after_step=1, decoder_lr=.001)
        update_training_learning_rates(model, optimizer, 1, config)
        tensors = {n: p.detach().clone() for n, p in model.named_parameters() if n != '_specular_latents'}
        states = {name: copy.deepcopy(model.optimizer.state[getattr(model, attr)]) for name, attr in model.fields.items() if name != 'specular_latents'}
        groups = copy.deepcopy([g for g in model.optimizer.state_dict()['param_groups'] if g['name'] != 'specular_latents'])
        latent = model._specular_latents.detach().clone(); head = decoder.head.weight.detach().clone()
        for step in (2, 3):
            self.assertTrue(base_frozen_at(step, config))
            freeze_base_gaussians(model); update_training_learning_rates(model, optimizer, step, config)
            render(make_camera('cuda'), model, decoder)['hdr'].mean().backward()
            self.assertGreater(float(model._specular_latents.grad.norm()), 0.)
            self.assertGreater(float(decoder.head.weight.grad.norm()), 0.)
            model.optimizer.step(); optimizer.step()
            model.optimizer.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
        for name, before in tensors.items():
            torch.testing.assert_close(getattr(model, name), before, rtol=0, atol=0)
        for name, attr in model.fields.items():
            if name != 'specular_latents':
                assert_nested_equal(self, states[name], model.optimizer.state[getattr(model, attr)])
        assert_nested_equal(self, groups, [g for g in model.optimizer.state_dict()['param_groups'] if g['name'] != 'specular_latents'])
        self.assertFalse(torch.equal(latent, model._specular_latents))
        self.assertFalse(torch.equal(head, decoder.head.weight))

    def test_cli_boundary_resume_topology_and_render_mask_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); scene = root/'scene'; scene.mkdir()
            Image.new('RGB', (24, 24), (255, 200, 140)).save(scene/'view.png')
            matrix = np.eye(4); matrix[2, 3] = 3
            (scene/'transforms_train.json').write_text(json.dumps(dict(camera_angle_x=.7,
                frames=[dict(file_path='./view.png', transform_matrix=matrix.tolist())])))
            (root/'priors/view').mkdir(parents=True)
            np.save(root/'priors/view/step_3.npy', np.full((24, 24, 3), 5., np.float32))
            common = [sys.executable, str(ROOT/'train.py'), '--source', str(scene), '--iterations', '4',
                '--initial-points', '50', '--max-points', '70', '--max-dimension', '24', '--save-every', '1',
                '--log-every', '1', '--densify-from', '1', '--densify-until', '10', '--densify-interval', '1',
                '--opacity-reset-interval', '1']
            def run(args, ok=True):
                result = subprocess.run(common+args, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2'), capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, ok, result.stdout+result.stderr)
                return result
            run(['--output', str(root/'full'), '--decoder-type', 'recurrent_logev', '--decoder-hidden', '8',
                '--soft-mask-mode', 'channel', '--soft-mask-threshold', '.95', '--decoder-warmup-steps', '2',
                '--freeze-base-after-step', '2', '--distill-mask-mode', 'channel', '--prior-mode', 'final_only',
                '--prior-target-mode', 'final_progressive', '--prior-dir', str(root/'priors'), '--consensus-start-step', '0'])
            a = torch.load(root/'full/checkpoint_000002.pt', weights_only=False)
            b = torch.load(root/'full/checkpoint_000004.pt', weights_only=False)
            for attr in a['gaussians']['state_dict']:
                if attr != '_specular_latents':
                    torch.testing.assert_close(a['gaussians']['state_dict'][attr], b['gaussians']['state_dict'][attr], rtol=0, atol=0)
            for ga, gb in zip(a['gaussians']['optimizer']['param_groups'], b['gaussians']['optimizer']['param_groups']):
                if ga['name'] != 'specular_latents':
                    assert_nested_equal(self, ga, gb)
                    for pid in ga['params']:
                        assert_nested_equal(self, a['gaussians']['optimizer']['state'].get(pid), b['gaussians']['optimizer']['state'].get(pid))
            self.assertEqual(a['decoder_optimizer']['state'], {})
            self.assertGreater(float(b['gaussians']['state_dict']['_specular_latents'].abs().sum()), 0.)
            logs = [json.loads(s) for s in (root/'full/train_metrics.jsonl').read_text().splitlines()]
            self.assertEqual(logs[1]['distill'], 0.)
            self.assertEqual(logs[1]['latent_grad_norm'], 0.)
            self.assertTrue(logs[2]['base_frozen']); self.assertGreater(logs[2]['decoder_grad_norm'], 0.)
            self.assertGreater(logs[2]['latent_grad_norm'], 0.)
            self.assertEqual(logs[2]['geometry_grad_norm'], 0.)
            for checkpoint in (2, 3):
                destination = root/f'resume{checkpoint}'
                run(['--output', str(destination), '--resume', str(root/f'full/checkpoint_{checkpoint:06d}.pt')])
                saved = torch.load(destination/'checkpoint_000004.pt', weights_only=False)
                self.assertEqual(saved['config']['soft_mask_mode'], 'channel')
                self.assertEqual(saved['config']['freeze_base_after_step'], 2)
                self.assertEqual(saved['config']['decoder_lr_initial'], .001)
                for key in b['decoder']:
                    torch.testing.assert_close(b['decoder'][key], saved['decoder'][key], rtol=0, atol=1e-7)
                self.assertAlmostEqual(saved['decoder_optimizer']['param_groups'][0]['lr'], .0001)
            for flag, value in [('--soft-mask-mode', 'pixel_max'), ('--freeze-base-after-step', '3')]:
                result = run(['--output', str(root/'bad'), '--resume', str(root/'full/checkpoint_000002.pt'), flag, value], ok=False)
                self.assertIn('Resume configuration differs', result.stderr)
            command = [sys.executable, str(ROOT/'render.py'), '--checkpoint', str(root/'full/checkpoint_000004.pt'),
                '--output', str(root/'render'), '--split', 'train']
            result = subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2'), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            masks = list((root/'render').glob('*_step*_mask.npy'))
            self.assertEqual(len(masks), 3)
            self.assertTrue(all(np.load(p).shape == (24, 24, 3) for p in masks))
            self.assertEqual(len(list((root/'render').glob('*_effective_ev.png'))), 3)
