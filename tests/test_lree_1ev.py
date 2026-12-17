import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from hdr_nvs.checkpoint import load_checkpoint, save_checkpoint
from hdr_nvs.data import RecurrentHDRPriors
from hdr_nvs.decoder import LatentLoopEVDecoder, build_decoder
from hdr_nvs.losses import compute_stepwise_hdr_distill_loss
from hdr_nvs.training import apply_decoder_warmup, freeze_base_gaussians
from test_core import make_camera, make_model

ROOT = Path(__file__).resolve().parents[1]


class LREEUnitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61)

    def test_one_ev_monotonicity_channel_mask_and_exposure_shifting(self):
        decoder = LatentLoopEVDecoder(hidden_dim=8)
        base = torch.rand(2, 3, 7, 9)*1.2
        base[0, :, 0, 0] = 0
        latent = torch.randn(2, 16, 7, 9)
        out = decoder(base, latent, torch.randn_like(base))
        previous = base
        for k, (image, delta, mask) in enumerate(zip(out['hdr_steps'], out['delta_ev_steps'], out['soft_masks'])):
            self.assertEqual(mask.shape, base.shape)
            torch.testing.assert_close(mask, torch.sigmoid(40*(previous/(2**k)-.90)))
            self.assertTrue(((delta > 0) & (delta < math.log(2))).all())
            self.assertTrue((image >= previous).all())
            self.assertTrue((image <= 2*previous+1e-6).all())
            torch.testing.assert_close(image, previous*torch.exp(delta*mask))
            self.assertTrue((image[0, :, 0, 0] == 0).all())
            previous = image
        self.assertIs(out['hdr'], out['I_hdr'])
        self.assertIs(out['masks'], out['soft_masks'])

    def test_dark_gate_isolates_nonzero_feedback(self):
        decoder = LatentLoopEVDecoder(hidden_dim=8)
        # A trained, deliberately nonzero feedback head makes the gate test
        # independent of the required zero initialization.
        with torch.no_grad():
            decoder.encoder[-1].weight.fill_(.1)
            decoder.encoder[-1].bias.fill_(.5)
        latent = torch.randn(1, 16, 7, 9)
        out = decoder(torch.rand(1, 3, 7, 9)*.499, latent,
                      torch.randn(1, 3), return_latent_steps=True)
        for state in out['latent_steps']:
            self.assertLess(float((state-latent).abs().max()), 1e-4)

    def test_final_only_bptt_encoder_decoder_and_latent(self):
        decoder = LatentLoopEVDecoder(hidden_dim=8)
        self.assertTrue((decoder.encoder[-1].weight == 0).all())
        latent = torch.randn(1, 16, 7, 9, requires_grad=True)
        base = torch.full((1, 3, 7, 9), 1.1)
        rays = torch.randn_like(base)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=.001)
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            latent.grad = None
            out = decoder(base, latent, rays)
            out['hdr_steps'][-1].square().mean().backward()
            for parameters in ([latent], list(decoder.encoder.parameters()), list(decoder.decoder.parameters())):
                grads = [p.grad for p in parameters if p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
            if iteration == 0:
                # Zero-init blocks the encoder's first layer only on update 1.
                self.assertEqual(float(decoder.encoder[0].weight.grad.abs().sum()), 0)
            else:
                self.assertGreater(float(decoder.encoder[0].weight.grad.abs().sum()), 0)
            optimizer.step()

    def test_extrapolation_and_checkpoint_exact_round_trip(self):
        decoder = build_decoder('lree_1ev', hidden_dim=8)
        base, latent, rays = torch.rand(1, 3, 7, 9), torch.randn(1, 16, 7, 9), torch.randn(1, 3)
        out = decoder(base, latent, rays)
        four = decoder(base, latent, rays, infer_steps=4)
        self.assertEqual(decoder.steps, 3)
        self.assertEqual(len(four['hdr_steps']), 4)
        torch.testing.assert_close(out['hdr'], four['hdr_steps'][2], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'loop.pt'
            save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 5, {})
            _, restored, _, saved = load_checkpoint(path, 'cpu')
            self.assertEqual(saved['config']['decoder_type'], 'lree_1ev')
            torch.testing.assert_close(four['hdr'], restored(base, latent, rays, infer_steps=4)['hdr'], rtol=0, atol=0)
            for key in ('recurrent_steps', 'max_step_ev', 'soft_mask_threshold', 'soft_mask_sharpness', 'soft_mask_mode'):
                bad = torch.load(path, weights_only=False)
                bad['config'][key] = 'invalid'
                other = Path(directory)/'bad.pt'
                torch.save(bad, other)
                with self.assertRaises(ValueError):
                    load_checkpoint(other, 'cpu')
        for value in (0, -1, 1.5, True, 101):
            with self.subTest(steps=value), self.assertRaises(ValueError):
                decoder(base, latent, rays, infer_steps=value)
        for kwargs in (dict(steps=0), dict(max_step_ev=2.), dict(soft_mask_mode='pixel_max'),
                       dict(soft_mask_threshold=float('nan')), dict(soft_mask_sharpness=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LatentLoopEVDecoder(**kwargs)

    def test_progressive_targets_align_once_and_cap_all_three_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root/'view.png'
            obs = SimpleNamespace(image_path=image, camera=SimpleNamespace(width=4, height=3))
            target = torch.full((1, 3, 3, 4), .2)
            target[:, :, 0, 0] = 1.
            scene = SimpleNamespace(train=[obs], test=[], image=lambda *args: target)
            (root/'view').mkdir()
            final = np.full((3, 4, 3), .4, dtype=np.float32)
            final[0, 0] = [32., 10., 3.]
            np.save(root/'view/step_3.npy', final)
            # The actual cache's last native step takes precedence, as before.
            np.save(root/'view/final.npy', final*10)
            priors = RecurrentHDRPriors(root, scene, prior_target_mode='ev1_progressive')
            stages = priors.get(obs, 'cpu')
            aligned = torch.from_numpy(final).permute(2, 0, 1)[None]*.5
            for stage, cap in zip(stages, (2., 4., 8.)):
                torch.testing.assert_close(stage, aligned.clamp(0, cap))
            self.assertEqual([float(s.max()) for s in stages], [2., 4., 8.])
            # The shared log-Charbonnier loss reaches every predicted stage.
            predicted = [s*.8 for s in stages]
            for s in predicted:
                s.requires_grad_()
            loss = compute_stepwise_hdr_distill_loss(dict(hdr=predicted[-1], hdr_steps=predicted),
                    stages, target, step=1, consensus_start_step=0, distill_mask_mode='channel')
            loss.backward()
            self.assertTrue(all(float(s.grad.abs().sum()) > 0 for s in predicted))
            with self.assertRaisesRegex(ValueError, 'Held-out'):
                priors._load(str(root/'heldout.png'), 4, 3)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class LREECudaTests(unittest.TestCase):
    def test_real_gaussian_bptt_and_two_stage_freeze(self):
        from hdr_nvs.renderer import render
        torch.manual_seed(62)
        model = make_model('cuda')
        with torch.no_grad():
            model._opacity.fill_(3)
            model._scaling.fill_(-1.5)
            model._features_dc.add_(2.)
            model._specular_latents.normal_(0, .1)
        decoder = LatentLoopEVDecoder(hidden_dim=8).cuda()
        camera = make_camera('cuda')
        apply_decoder_warmup(model, decoder, 1, 1)
        initial_latents = model._specular_latents.detach().clone()
        with patch.object(decoder, 'forward', side_effect=AssertionError('Called during stage 1')):
            render(camera, model, decoder, enable_specular=False)['hdr'].mean().backward()
        self.assertTrue(all(p.grad is None for p in decoder.parameters()))
        self.assertIsNone(model._specular_latents.grad)
        model.optimizer.zero_grad(set_to_none=True)
        apply_decoder_warmup(model, decoder, 2, 1)
        freeze_base_gaussians(model)
        original = {name: getattr(model, attr).detach().clone() for name, attr in model.fields.items()}
        prediction = render(camera, model, decoder)
        prediction['hdr_steps'][-1].square().mean().backward()
        for module in (decoder.encoder, decoder.decoder):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
        self.assertTrue(torch.isfinite(model._specular_latents.grad).all())
        self.assertGreater(float(model._specular_latents.grad.abs().sum()), 0)
        model.optimizer.step()
        for name, attr in model.fields.items():
            if name != 'specular_latents':
                self.assertIsNone(getattr(model, attr).grad)
                torch.testing.assert_close(original[name], getattr(model, attr), rtol=0, atol=0)
        self.assertFalse(torch.equal(initial_latents, model._specular_latents))

    def test_cli_defaults_resume_and_extrapolated_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root/'scene'
            scene.mkdir()
            Image.new('RGB', (24, 24), (255, 240, 210)).save(scene/'view.png')
            matrix = np.eye(4)
            matrix[2, 3] = 3
            (scene/'transforms_train.json').write_text(json.dumps(dict(camera_angle_x=.7,
                frames=[dict(file_path='./view.png', transform_matrix=matrix.tolist())])))
            common = [sys.executable, str(ROOT/'train.py'), '--source', str(scene), '--iterations', '3',
                      '--initial-points', '50', '--max-points', '60', '--max-dimension', '24',
                      '--save-every', '1', '--densify-from', '100']
            def run(args, success=True):
                r = subprocess.run(args, env=dict(os.environ, OMP_NUM_THREADS='2'),
                                   cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(r.returncode == 0, success, r.stdout+r.stderr)
                return r
            full = root/'full'
            run(common+['--output', str(full), '--decoder-type', 'lree_1ev', '--decoder-hidden', '8',
                        '--decoder-warmup-steps', '2', '--freeze-base-after-step', '2'])
            config = json.loads((full/'config.json').read_text())
            self.assertEqual((config['max_step_ev'], config['soft_mask_threshold'], config['soft_mask_mode']),
                             (1., .90, 'channel'))
            run(common+['--output', str(root/'resume'), '--resume', str(full/'checkpoint_000001.pt')])
            bad = run(common+['--output', str(root/'bad'), '--resume', str(full/'checkpoint_000001.pt'),
                              '--recurrent-steps', '4'], success=False)
            self.assertIn('recurrent_steps', bad.stderr)
            run([sys.executable, str(ROOT/'render.py'), '--checkpoint', str(full/'checkpoint_000003.pt'),
                 '--output', str(root/'render'), '--split', 'train', '--components', '--infer-steps', '4',
                 '--decoder-type', 'lree_1ev', '--benchmark-repeats', '2'])
            metrics = json.loads((root/'render/metrics.json').read_text())
            self.assertEqual(metrics['infer_steps'], 4)
            self.assertEqual(len(metrics['per_view'][0]['sat_effective_ev_mean']), 4)
            self.assertGreater(metrics['inference_benchmark']['fps'], 0)


if __name__ == '__main__':
    unittest.main()
