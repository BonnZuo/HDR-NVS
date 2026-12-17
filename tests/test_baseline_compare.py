import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from hdr_nvs.gaussian_model import GaussianModel
from hdr_nvs.training import freeze_base_gaussians


class DualSHTests(unittest.TestCase):
    def model(self):
        m = GaussianModel(3, 0, device='cpu', color_mode='dual_sh_gain')
        m.create_from_pcd(torch.tensor([[0., 0., 0.], [1., 0., 0.]]), torch.full((2, 3), .5))
        m.training_setup()
        return m

    def test_topology_checkpoint_and_ply(self):
        m = self.model()
        with torch.no_grad():
            m._gain_dc[0].fill_(.7)
        m.prune_points(torch.tensor([False, True]))
        self.assertEqual(tuple(m._gain_rest.shape), (1, 15, 3))
        n = GaussianModel(3, 0, device='cpu', color_mode='dual_sh_gain')
        n.restore(m.capture())
        self.assertTrue(torch.equal(n._gain_dc, m._gain_dc))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'cloud.ply'
            m.save_ply(path)
            n.load_ply(path)
            self.assertTrue(torch.equal(n._gain_dc, m._gain_dc))
            self.assertTrue(torch.equal(n._gain_rest, m._gain_rest))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for gsplat")
    def test_six_channel_single_raster(self):
        from gsplat import rasterization
        from hdr_nvs.camera import Camera
        from hdr_nvs.renderer import render
        from hdr_nvs.decoder import build_decoder
        m = GaussianModel(3, 0, device='cuda', color_mode='dual_sh_gain')
        m.create_from_pcd([[0, 0, 2], [.1, .1, 2]], [[.5, .5, .5], [.5, .5, .5]])
        m.active_sh_degree = 3
        with torch.no_grad():
            m._gain_dc.fill_(1.)
        camera = Camera(torch.eye(4), torch.tensor([[30., 0, 12], [0, 30, 12], [0, 0, 1]]), 24, 24)
        decoder = build_decoder('cnn', latent_dim=0, hidden_dim=4).cuda()
        with patch('gsplat.rasterization', wraps=rasterization) as raster:
            pred = render(camera, m, decoder, enable_specular=True)
            self.assertEqual(raster.call_count, 1)
            self.assertEqual(raster.call_args.kwargs['colors'].shape[-1], 6)
        self.assertTrue((pred['hdr'] >= pred['base']).all())
        self.assertGreater(float(pred['hdr'].max()), float(pred['base'].max()))
        warming = render(camera, m, decoder, enable_specular=False)
        self.assertTrue(torch.equal(warming['hdr'], warming['base']))

    def test_offline_hdr_gradients_above_one(self):
        from hdr_nvs.losses import offline_hdr_loss
        prediction = torch.full((1, 3, 8, 8), 2., requires_grad=True)
        teacher = torch.full_like(prediction, 4.)
        loss = offline_hdr_loss(prediction, teacher)['total']
        loss.backward()
        self.assertGreater(float(loss), 0.)
        self.assertTrue((prediction.grad < 0).all())

    def test_postprocessor_alignment_and_dark_frame(self):
        from hdr_nvs.postprocess import RecurrentHDRPostprocessor
        calls = []
        def infer(generator, array, **kwargs):
            calls.append(kwargs)
            return {'hdr': array * 2}
        post = RecurrentHDRPostprocessor(None, infer)
        ldr = torch.full((1, 3, 4, 4), .4)
        self.assertTrue(torch.allclose(post(ldr), ldr))
        self.assertEqual(calls[0]['steps'], 3)
        self.assertTrue(calls[0]['force_steps'])
        self.assertTrue(torch.equal(post(torch.zeros_like(ldr)), torch.zeros_like(ldr)))
        self.assertEqual(len(calls), 1)

    def test_freeze_keeps_base_identical(self):
        m = self.model()
        before = {k: getattr(m, v).detach().clone() for k, v in m.fields.items() if k not in ('gain_dc', 'gain_rest')}
        freeze_base_gaussians(m)
        loss = m._gain_dc.sum() + m._gain_rest.sum()
        loss.backward()
        m.optimizer.step()
        for k, value in before.items():
            self.assertTrue(torch.equal(value, getattr(m, m.fields[k])))
        self.assertTrue((m._gain_dc != 0).all())


if __name__ == '__main__':
    unittest.main()
