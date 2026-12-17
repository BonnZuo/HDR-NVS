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
from hdr_nvs.data import SceneDataset, RecurrentHDRPriors, align_hdr_scale
from hdr_nvs.decoder import RecurrentLogEVDecoder
from hdr_nvs.losses import compute_stepwise_hdr_distill_loss, consensus_weights
from hdr_nvs.metrics import hdr_metrics

ROOT = Path(__file__).resolve().parents[1]


class DistillTests(unittest.TestCase):
    def test_scale_alignment_and_empty_mask(self):
        reference = torch.rand(1, 3, 8, 8)*.6+.1
        aligned, scale = align_hdr_scale(reference*3.5, reference, reference)
        self.assertLess(float((aligned-reference).abs().max()), 1e-5)
        self.assertAlmostEqual(float(scale), 1/3.5, places=6)
        _, scale = align_hdr_scale(reference, reference, torch.ones_like(reference))
        self.assertEqual(float(scale), 1.)

    def test_all_stage_gradients_and_warmup(self):
        torch.manual_seed(24)
        decoder = RecurrentLogEVDecoder(hidden_dim=8)
        latent = torch.randn(1, 16, 8, 8, requires_grad=True)
        out = decoder(torch.ones(1, 3, 8, 8), latent, torch.randn(1, 3, 8, 8))
        teachers = [torch.full_like(out['hdr'], 2**t) for t in (1, 2, 3)]
        target = torch.ones_like(out['hdr'])
        for t in range(3):
            loss = compute_stepwise_hdr_distill_loss(out, teachers, target, 501,
                step_weights=[float(t == k) for k in range(3)], decoder_warmup_steps=500)
            gradients = torch.autograd.grad(loss, [latent, *decoder.cell.parameters()], retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients))
        warm = compute_stepwise_hdr_distill_loss(out, teachers, target, 500, decoder_warmup_steps=500)
        self.assertEqual(float(warm), 0.)
        self.assertEqual(float(torch.autograd.grad(warm, latent, retain_graph=True)[0].abs().sum()), 0.)
        nonsat = compute_stepwise_hdr_distill_loss(out, teachers, target*.2, 501)
        self.assertEqual(float(nonsat), 0.)

    def test_consensus_stop_gradient_and_formula(self):
        image = torch.tensor([1., 2., 10.], requires_grad=True)
        teacher = torch.ones_like(image)
        weights = consensus_weights(image, teacher)
        self.assertFalse(weights.requires_grad)
        self.assertTrue(bool((weights[:-1] > weights[1:]).all()))
        self.assertGreaterEqual(float(weights.min()), .1)
        prediction = {'hdr': image.reshape(1, 3, 1, 1)}
        priors = [teacher.reshape_as(prediction['hdr'])]
        target = torch.ones_like(prediction['hdr'])
        loss = compute_stepwise_hdr_distill_loss(prediction, priors, target, 2000, prior_mode='final_only')
        residual = torch.log1p(image)-torch.log1p(teacher)
        expected = (weights*(torch.sqrt(residual.square()+1e-6)-.001)).sum()/(1+1e-6)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, image)[0], torch.autograd.grad(expected, image)[0])

    def test_metrics_scale_invariance_and_saturation(self):
        ref = torch.linspace(.1, 10, 192).reshape(1, 3, 8, 8)
        ldr = torch.full_like(ref, .3)
        values = hdr_metrics(ref/3.5, ref, ldr)
        self.assertGreater(values['hdr_mu_psnr'], 100)
        self.assertIsNone(values['hdr_log_psnr_saturated'])
        self.assertAlmostEqual(values['hdr_alignment_scale'], 3.5, places=5)

    def test_old_decoder_checkpoints_without_distill_fields(self):
        from hdr_nvs.checkpoint import save_checkpoint, load_checkpoint
        from hdr_nvs.decoder import build_decoder
        from test_core import make_model
        for architecture in ('cnn', 'unet', 'vae', 'cvae', 'recurrent_logev'):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temp:
                decoder = build_decoder(architecture, hidden_dim=8).eval()
                path = Path(temp)/'legacy.pt'
                save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 1, {})
                payload = torch.load(path, weights_only=False)
                payload['config'] = {}
                torch.save(payload, path)
                _, restored, _, saved = load_checkpoint(path, 'cpu')
                self.assertIsNone(saved['config']['prior_dir'])
                base, latent, rays = torch.rand(1, 3, 17, 19), torch.rand(1, 16, 17, 19), torch.rand(1, 3, 17, 19)
                with torch.no_grad():
                    if architecture == 'recurrent_logev':
                        before, after = decoder(base, latent, rays)['hdr'], restored(base, latent, rays)['hdr']
                    else:
                        before, after = decoder(latent, rays, base=base), restored(latent, rays, base=base)
                torch.testing.assert_close(before, after, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_each_stage_distills_to_gaussian_specular_latents(self):
        from hdr_nvs.renderer import render
        from test_core import make_model, make_camera
        model = make_model('cuda')
        decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.1).cuda()
        out = render(make_camera('cuda'), model, decoder)
        teachers = [torch.full_like(out['hdr'], 2**t) for t in (1, 2, 3)]
        for t in range(3):
            loss = compute_stepwise_hdr_distill_loss(out, teachers, torch.ones_like(out['hdr']), 501,
                step_weights=[float(k == t) for k in range(3)])
            gradients = torch.autograd.grad(loss, [model._specular_latents, *decoder.cell.parameters()], retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_train_only_priors_fallback_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene_path, priors = root/'scene', root/'priors'
            scene_path.mkdir()
            matrix = np.eye(4)
            matrix[2, 3] = 3
            for split in ('train', 'test'):
                Image.new('RGB', (24, 24), (255, 255, 255)).save(scene_path/f'{split}.png')
                (scene_path/f'transforms_{split}.json').write_text(json.dumps(dict(camera_angle_x=.7,
                    frames=[dict(file_path=f'./{split}.png', transform_matrix=matrix.tolist())])))
            (priors/'train').mkdir(parents=True)
            np.save(priors/'train/final.npy', np.full((24, 24, 3), 10., np.float32))
            scene = SceneDataset(scene_path, max_dimension=24, initial_points=50)
            loader = RecurrentHDRPriors(priors, scene)
            stages = loader.get(scene.train[0], 'cpu')
            self.assertEqual([float(t.max()) for t in stages], [4., 10., 10.])
            with patch('numpy.load', side_effect=AssertionError('Heldout prior IO')):
                with self.assertRaisesRegex(ValueError, 'Held-out'):
                    loader.get(scene.test[0], 'cpu')
            common = [sys.executable, str(ROOT/'train.py'), '--source', str(scene_path),
                '--iterations', '3', '--initial-points', '50', '--max-points', '60',
                '--max-dimension', '24', '--save-every', '1', '--log-every', '1', '--densify-from', '100']
            def run(args, ok=True):
                result = subprocess.run(common+args, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2'), capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, ok, result.stdout+result.stderr)
            run(['--output', str(root/'full'), '--prior-dir', str(priors), '--decoder-type', 'recurrent_logev',
                 '--decoder-hidden', '8', '--decoder-warmup-steps', '1'])
            run(['--output', str(root/'resume'), '--resume', str(root/'full/checkpoint_000001.pt')])
            full = torch.load(root/'full/checkpoint_000003.pt', weights_only=False)
            resumed = torch.load(root/'resume/checkpoint_000003.pt', weights_only=False)
            for key in full['decoder']:
                torch.testing.assert_close(full['decoder'][key], resumed['decoder'][key], rtol=0, atol=1e-7)
            run(['--output', str(root/'bad'), '--resume', str(root/'full/checkpoint_000001.pt'), '--distill-weight', '.2'], ok=False)
            logs = [json.loads(s) for s in (root/'full/train_metrics.jsonl').read_text().splitlines()]
            self.assertEqual(logs[0]['distill'], 0.)
            self.assertGreater(logs[-1]['distill'], 0.)
