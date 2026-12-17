"""SH ablation contracts: topology, serialization, and actual CUDA gradients."""
from pathlib import Path
import tempfile
import unittest

import torch

from hdr_nvs import GaussianModel, SpecularDecoder
from hdr_nvs.checkpoint import save_checkpoint, load_checkpoint
from hdr_nvs.losses import hdr_loss
from test_core import make_camera


class ColorModeTests(unittest.TestCase):
    def test_mode_topology_ply_and_checkpoint(self):
        for mode in ('sh_residual', 'sh0_residual', 'full_latent'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                model = GaussianModel(3, 16, 'cpu', mode)
                model.create_from_pcd([[0, 0, 2], [.1, .1, 2.1]], [[.2, .3, .4]]*2)
                model.training_setup()
                for _ in range(5):
                    model.oneupSHdegree()
                self.assertEqual(model.active_sh_degree, 3 if mode == 'sh_residual' else 0)
                if mode == 'full_latent':
                    self.assertFalse(any('features' in n for n, _ in model.named_parameters()))
                    self.assertFalse({'f_dc', 'f_rest'} & {g['name'] for g in model.optimizer.param_groups})
                sum(p.square().sum() for p in model.parameters()).backward()
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    model._scaling.fill_(-8)
                model.densify_and_clone(torch.ones(2), 0, 1)
                model.prune_points(torch.tensor([False, True, False, False]))
                decoder = SpecularDecoder(16, 8, initial_residual=.25 if mode == 'full_latent' else .01)
                opt = torch.optim.Adam(decoder.parameters())
                path = Path(directory)
                model.save_ply(path/'cloud.ply')
                other = GaussianModel(3, 16, 'cpu', mode)
                other.load_ply(path/'cloud.ply')
                for a, b in zip(model.parameters(), other.parameters()):
                    torch.testing.assert_close(a, b)
                save_checkpoint(path/'model.pt', model, decoder, opt, 5, {})
                other, dec, _, _ = load_checkpoint(path/'model.pt', 'cpu', training=True)
                self.assertEqual(other.color_mode, mode)
                for a, b in zip(model.parameters(), other.parameters()):
                    torch.testing.assert_close(a, b)
                # Both optimizer state and topology must survive the next update.
                for m in (model, other):
                    sum(p.square().sum() for p in m.parameters()).backward()
                    m.optimizer.step()
                for a, b in zip(model.parameters(), other.parameters()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_full_latent_geometry_gradient_after_latent_warmup(self):
        from hdr_nvs.renderer import render
        torch.manual_seed(7)
        model = GaussianModel(3, 32, 'cuda', 'full_latent')
        model.create_from_pcd([[0, 0, 2], [.15, .1, 2.1]], [[.2, .3, .4]]*2)
        model.training_setup()
        with torch.no_grad():
            model._scaling[:, 0] -= 0.5
        decoder = SpecularDecoder(32, 16, initial_residual=.25).cuda()
        optimizer = torch.optim.Adam(decoder.parameters())
        camera = make_camera('cuda')
        for step in range(2):
            prediction = render(camera, model, decoder, with_depth=True)
            self.assertEqual(prediction['latent'].shape, (1, 32, 24, 24))
            self.assertEqual(prediction['base'].count_nonzero().item(), 0)
            torch.testing.assert_close(prediction['hdr'], prediction['specular'])
            target = torch.rand_like(prediction['ldr'])*.6
            hdr_loss(prediction, target, alpha=0)['total'].backward()
            self.assertGreater(model._specular_latents.grad.norm().item(), 0)
            if step == 1:
                for attr in ('_xyz', '_opacity', '_scaling', '_rotation'):
                    grad = getattr(model, attr).grad
                    self.assertTrue(torch.isfinite(grad).all(), attr)
                    self.assertGreater(grad.abs().sum().item(), 0, attr)
            model.optimizer.step()
            optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            save_checkpoint(path, model, decoder, optimizer, 2, {})
            restored, dec, _, _ = load_checkpoint(path)
            with torch.no_grad():
                torch.testing.assert_close(render(camera, model, decoder)['hdr'],
                                           render(camera, restored, dec)['hdr'], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
