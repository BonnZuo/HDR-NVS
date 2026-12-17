import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hdr_nvs.checkpoint import DISTILL_FIX_DEFAULTS, load_checkpoint, save_checkpoint
from hdr_nvs.data import SceneDataset, RecurrentHDRPriors
from hdr_nvs.decoder import RecurrentLogEVDecoder, build_decoder
from hdr_nvs.losses import hdr_loss, compute_stepwise_hdr_distill_loss, base_upper_loss, saturation_mask
from hdr_nvs.training import freeze_base_gaussians
from test_core import make_model, make_camera

ROOT = Path(__file__).resolve().parents[1]


class ChannelFixTests(unittest.TestCase):
    def test_unclipped_l1_pulls_overexposed_channel_back(self):
        image = torch.full((1, 3, 3, 3), 1.3, requires_grad=True)
        target = torch.full_like(image, .92)
        prediction = dict(hdr=image, ldr=image.clamp(0, 1), specular=image*.1)
        old = hdr_loss(prediction, target, lambda_ssim=0, regularize=False)
        self.assertEqual(float(torch.autograd.grad(old['reconstruction'], image, retain_graph=True)[0].abs().sum()), 0.)
        new = hdr_loss(prediction, target, lambda_ssim=0, regularize=False, distill_mask_mode='channel')
        grad = torch.autograd.grad(new['reconstruction'], image)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad > 0).all())  # Gradient descent subtracts this: pulls HDR downward.
        self.assertTrue(((image-.1*grad)-target).abs().mean() < (image-target).abs().mean())
        # SSIM stays on [0,1], including extremely large HDR values.
        huge = image.detach()*1e8
        self.assertTrue(torch.isfinite(hdr_loss(dict(hdr=huge, ldr=huge.clamp(0, 1)), target,
                                               regularize=False, distill_mask_mode='channel')['total']))

    def test_channel_selection_boundary_and_normalization(self):
        target = torch.tensor([.985, .98, 1.]).reshape(1, 3, 1, 1)
        image = torch.full_like(target, 2., requires_grad=True)
        teacher = torch.full_like(image, 4.)
        mask = saturation_mask(target, 'channel')
        torch.testing.assert_close(mask, torch.tensor([1., 0., 1.]).reshape_as(target))
        self.assertEqual(mask.dtype, torch.float32)
        loss = compute_stepwise_hdr_distill_loss({'hdr': image}, [teacher], target, 1,
            prior_mode='final_only', consensus_start_step=0, distill_mask_mode='channel')
        r = torch.log1p(image)-torch.log1p(teacher)
        expected = (mask*(torch.sqrt(r.square()+1e-6)-.001)).sum()/(mask.sum()+1e-6)
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        grad = torch.autograd.grad(loss, image)[0]
        self.assertEqual(float(grad[:, 1].abs().sum()), 0.)
        self.assertTrue((grad[:, [0, 2]].abs() > 0).all())
        prediction = dict(hdr=image, ldr=image.clamp(0, 1), specular=torch.ones_like(image))
        regularized = hdr_loss(prediction, target, distill_mask_mode='channel')
        self.assertAlmostEqual(float(regularized['regularization']), 1/3, places=6)
        zero = compute_stepwise_hdr_distill_loss({'hdr': image}, [teacher], target*0, 1,
            prior_mode='final_only', distill_mask_mode='channel')
        self.assertEqual(float(zero), 0.)

    def test_base_upper_penalty_and_default_compatibility(self):
        base = torch.tensor([.5, 1., 1.5], requires_grad=True)
        penalty = base_upper_loss(base)
        torch.testing.assert_close(penalty, torch.tensor(.5/3))
        torch.testing.assert_close(torch.autograd.grad(penalty, base)[0], torch.tensor([0., 0., 1/3]))
        image = torch.full((1, 3, 3, 3), .6, requires_grad=True)
        prediction = dict(base=base.reshape(1, 3, 1, 1), hdr=image, ldr=image, specular=image*.1)
        target = torch.full_like(image, .5)
        old = hdr_loss(prediction, target)
        new = hdr_loss(prediction, target, base_upper_weight=.1)
        torch.testing.assert_close(new['total'], old['total']+.1*penalty)
        # Exact reference implementation from the previous accepted run.
        archive = ROOT/'outputs/recurrenthdr_fix_report/source_before.tar.gz'
        if archive.exists():
            with tarfile.open(archive) as source, tempfile.TemporaryDirectory() as temp:
                text = source.extractfile('hdr_nvs/losses.py').read()
                file = Path(temp)/'old_losses.py'
                file.write_bytes(text)
                spec = importlib.util.spec_from_file_location('old_losses', file)
                module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
                expected = module.hdr_loss(prediction, target)
                self.assertEqual(old.keys(), expected.keys())
                for key in old:
                    torch.testing.assert_close(old[key], expected[key], rtol=0, atol=0)
                for mode in ('pixel_any', 'channel'):
                    out = hdr_loss(prediction, target, distill_mask_mode=mode)
                    self.assertTrue(torch.isfinite(out['total']))

    def test_progressive_caps_scale_alignment_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new('RGB', (3, 1), (100, 100, 100)).save(root/'view.png')
            matrix = np.eye(4); matrix[2, 3] = 3
            (root/'transforms_train.json').write_text(json.dumps(dict(camera_angle_x=.7,
                frames=[dict(file_path='./view.png', transform_matrix=matrix.tolist())])))
            scene = SceneDataset(root, max_dimension=3, initial_points=5)
            ldr = scene.target(scene.train[0], 'cpu')
            # First pixel fixes a 3.5x scale; other pixels are outside the scale mask.
            ldr[:, :, 0, 1:] = 1.
            scene.image = lambda *args: ldr
            final = ldr.clone(); final[:, :, 0, 1] = 6.; final[:, :, 0, 2] = 2.
            directory = root/'priors/view'; directory.mkdir(parents=True)
            np.save(directory/'step_3.npy', (final*3.5)[0].permute(1, 2, 0).numpy())
            loader = RecurrentHDRPriors(root/'priors', scene, prior_target_mode='final_progressive')
            stages = loader.get(scene.train[0], 'cpu')
            for value, expected in zip(stages, [final.clamp(0, 1.5), final.clamp(0, 3), final]):
                torch.testing.assert_close(value, expected, rtol=0, atol=1e-6)
            self.assertTrue((stages[0] <= stages[1]).all() and (stages[1] <= stages[2]).all())
            self.assertTrue((stages[0][:, :, 0, 1] < stages[1][:, :, 0, 1]).all())
            self.assertTrue((stages[1][:, :, 0, 1] < stages[2][:, :, 0, 1]).all())
            scales = loader._load(str(scene.train[0].image_path), 3, 1)[1]
            self.assertEqual(len(set(scales)), 1)
            for caps in ([3., 1.5], [1.5], [1.5, float('nan')]):
                with self.assertRaises(ValueError):
                    RecurrentHDRPriors(root/'priors', scene, prior_target_mode='final_progressive', progressive_caps=caps)

    def test_old_checkpoint_fix_defaults_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'old.pt'
            decoder = RecurrentLogEVDecoder(hidden_dim=8)
            save_checkpoint(path, make_model(), decoder, torch.optim.Adam(decoder.parameters()), 1, {})
            saved = torch.load(path, weights_only=False)
            for key in DISTILL_FIX_DEFAULTS:
                saved['config'].pop(key)
            torch.save(saved, path)
            _, restored, _, upgraded = load_checkpoint(path, 'cpu')
            for key, value in DISTILL_FIX_DEFAULTS.items():
                self.assertEqual(upgraded['config'][key], value)
            inputs = torch.rand(1, 3, 5, 5), torch.rand(1, 16, 5, 5), torch.rand(1, 3, 5, 5)
            torch.testing.assert_close(decoder(*inputs)['hdr'], restored(*inputs)['hdr'], rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class FixCudaTests(unittest.TestCase):
    def test_detach_blocks_sh_but_retains_latent_and_decoder_gradients(self):
        from hdr_nvs.renderer import render
        for architecture in ('cnn', 'recurrent_logev'):
            with self.subTest(architecture=architecture):
                model = make_model('cuda')
                decoder = build_decoder(architecture, hidden_dim=8).cuda()
                out = render(make_camera('cuda'), model, decoder, detach_base_in_distill=True)
                torch.testing.assert_close(out['hdr'], out['distill_hdr'], rtol=0, atol=0)
                out['base'].retain_grad()
                loss = compute_stepwise_hdr_distill_loss(out, [torch.full_like(out['hdr'], 3.)],
                    torch.ones_like(out['hdr']), 1, prior_mode='final_only', consensus_start_step=0,
                    distill_mask_mode='channel', detach_base_in_distill=True)
                loss.backward()
                for attr in ('_features_dc', '_features_rest'):
                    grad = getattr(model, attr).grad
                    self.assertTrue(grad is None or grad.abs().sum() == 0)
                self.assertTrue(out['base'].grad is None or out['base'].grad.abs().sum() == 0)
                self.assertGreater(float(model._specular_latents.grad.abs().sum()), 0.)
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in decoder.parameters() if p.grad is not None), 0.)
                # Reconstruction/base-upper retain the ordinary base path.
                model.optimizer.zero_grad(set_to_none=True)
                out = render(make_camera('cuda'), model, decoder, detach_base_in_distill=True)
                hdr_loss(out, torch.full_like(out['hdr'], .8), distill_mask_mode='channel')['total'].backward()
                self.assertGreater(float(model._features_dc.grad.abs().sum()), 0.)

    def test_freeze_preserves_geometry_sh_adam_and_latent_updates(self):
        from hdr_nvs.renderer import render
        model = make_model('cuda'); decoder = RecurrentLogEVDecoder(hidden_dim=8, soft_mask_threshold=.1).cuda()
        render(make_camera('cuda'), model, decoder)['hdr'].mean().backward()
        model.optimizer.step(); model.optimizer.zero_grad(set_to_none=True)
        before = {attr: getattr(model, attr).detach().clone() for attr in model.fields.values()}
        freeze_base_gaussians(model)
        render(make_camera('cuda'), model, decoder)['hdr'].mean().backward()
        model.optimizer.step()
        for name, attr in model.fields.items():
            if name != 'specular_latents':
                self.assertIsNone(getattr(model, attr).grad)
                torch.testing.assert_close(getattr(model, attr), before[attr], rtol=0, atol=0)
        self.assertFalse(torch.equal(before['_specular_latents'], model._specular_latents))

    def test_zero_latent_vae_detach_preserves_noise_outputs_and_rng(self):
        from hdr_nvs.renderer import render
        for architecture in ('unet', 'vae', 'cvae'):
            model = make_model('cuda', latent_dim=0)
            decoder = build_decoder(architecture, latent_dim=0, hidden_dim=8).cuda()
            pseudo = torch.ones(1, 3, 24, 24, device='cuda')
            state = torch.cuda.get_rng_state()
            ordinary = render(make_camera('cuda'), model, decoder, posterior_target=pseudo)
            after = torch.cuda.get_rng_state()
            kl = getattr(decoder, 'kl_loss', None)
            torch.cuda.set_rng_state(state)
            detached = render(make_camera('cuda'), model, decoder, posterior_target=pseudo, detach_base_in_distill=True)
            torch.testing.assert_close(detached['hdr'], ordinary['hdr'], rtol=0, atol=0)
            torch.testing.assert_close(detached['distill_hdr'], ordinary['hdr'], rtol=0, atol=0)
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), after))
            if kl is not None:
                torch.testing.assert_close(decoder.kl_loss, kl, rtol=0, atol=0)

    def test_cli_weight_init_freeze_resume_and_new_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); scene = root/'scene'; scene.mkdir()
            matrix = np.eye(4); matrix[2, 3] = 3
            Image.new('RGB', (24, 24), (255, 245, 200)).save(scene/'train.png')
            (scene/'transforms_train.json').write_text(json.dumps(dict(camera_angle_x=.7,
                frames=[dict(file_path='./train.png', transform_matrix=matrix.tolist())])))
            (root/'priors/train').mkdir(parents=True)
            np.save(root/'priors/train/step_3.npy', np.full((24, 24, 3), 4., np.float32))
            common = [sys.executable, str(ROOT/'train.py'), '--source', str(scene), '--initial-points', '50',
                '--max-points', '60', '--max-dimension', '24', '--save-every', '1', '--log-every', '1',
                '--densify-from', '1', '--densify-until', '10', '--densify-interval', '1']
            def run(args, ok=True):
                p = subprocess.run(common+args, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2'), capture_output=True, text=True)
                self.assertEqual(p.returncode == 0, ok, p.stdout+p.stderr)
            run(['--output', str(root/'initial'), '--iterations', '2', '--decoder-type', 'recurrent_logev', '--decoder-hidden', '8'])
            initial = root/'initial/checkpoint_000002.pt'
            new = ['--prior-dir', str(root/'priors'), '--distill-mask-mode', 'channel', '--channel-sat-threshold', '.985',
                '--prior-target-mode', 'final_progressive', '--progressive-caps', '1.5,3', '--freeze-base-gs',
                '--detach-base-in-distill', '--base-upper-weight', '.1', '--consensus-start-step', '0']
            run(['--output', str(root/'full'), '--iterations', '3', '--init-checkpoint', str(initial), *new])
            run(['--output', str(root/'resume'), '--iterations', '3', '--resume', str(root/'full/checkpoint_000001.pt')])
            states = [torch.load(p, weights_only=False) for p in [initial, root/'full/checkpoint_000003.pt', root/'resume/checkpoint_000003.pt']]
            self.assertEqual(states[1]['step'], 3)
            self.assertEqual(states[1]['config']['initialization_step'], 2)
            self.assertEqual(states[1]['gaussians']['active_sh_degree'], states[0]['gaussians']['active_sh_degree'])
            for attr in states[0]['gaussians']['state_dict']:
                if attr != '_specular_latents':
                    torch.testing.assert_close(states[0]['gaussians']['state_dict'][attr], states[1]['gaussians']['state_dict'][attr], rtol=0, atol=0)
            for key in DISTILL_FIX_DEFAULTS:
                self.assertEqual(states[1]['config'][key], states[2]['config'][key])
            for key in states[1]['decoder']:
                torch.testing.assert_close(states[1]['decoder'][key], states[2]['decoder'][key], rtol=0, atol=1e-7)
            run(['--output', str(root/'bad'), '--iterations', '3', '--resume', str(root/'full/checkpoint_000001.pt'), '--channel-sat-threshold', '.99'], ok=False)
