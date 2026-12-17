import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from hdr_nvs import GaussianModel, OptimizationConfig, SpecularDecoder
from hdr_nvs.camera import Camera
from hdr_nvs.checkpoint import load_checkpoint, save_checkpoint
from hdr_nvs.data import SceneDataset, linear_to_srgb, srgb_to_linear
from hdr_nvs.losses import hdr_loss, ssim
from hdr_nvs.math_utils import eval_sh
from hdr_nvs.decoder import RecurrentLogEVDecoder

torch.set_num_threads(2)


def make_model(device="cpu", latent_dim=16):
    model = GaussianModel(3, latent_dim, device)
    model.create_from_pcd([[0, 0, 2], [0.2, 0.1, 2.2], [-0.2, -0.1, 1.8]],
                          [[0.2, 0.3, 0.4], [0.6, 0.5, 0.4], [0.3, 0.2, 0.1]])
    model.training_setup()
    return model


def make_camera(device="cpu", shift=0, size=24):
    view = torch.eye(4, device=device)
    view[0, 3] = -shift
    k = torch.tensor([[30, 0, size/2], [0, 30, size/2], [0, 0, 1]], dtype=torch.float32, device=device)
    return Camera(view, k, size, size)


class CoreTests(unittest.TestCase):
    def test_recurrent_monotonicity_bounds_and_extreme_inputs(self):
        torch.manual_seed(14)
        decoder = RecurrentLogEVDecoder(16, 8)
        base = torch.rand(2, 3, 7, 9)*2
        base[0, :, 0, 0] = 0
        base[1, :, 0, 0] = 1e30  # far beyond realistic HDR, with FP32 headroom
        latent = torch.randn(2, 16, 7, 9)
        with torch.no_grad():
            decoder.head.bias.fill_(100)  # exercise maximum allowed increments
            out = decoder(base, latent, torch.randn_like(base))
        previous = base.clamp_min(1e-4)
        for image, delta, mask in zip(out['hdr_steps'], out['delta_ev_steps'], out['masks']):
            self.assertTrue(torch.isfinite(image).all())
            self.assertTrue(torch.isfinite(delta).all())
            self.assertTrue((image >= previous).all())
            self.assertTrue((image <= previous*4.00001).all())
            self.assertTrue((delta >= 0).all() and (delta <= 2*np.log(2)).all())
            self.assertTrue((mask >= 0).all() and (mask <= 1).all())
            previous = image
        self.assertTrue((out['hdr'] <= base.clamp_min(1e-4)*64.001).all())

    def test_recurrent_final_step_gradients_and_masked_regularization(self):
        torch.manual_seed(15)
        decoder = RecurrentLogEVDecoder(16, 8)
        base = torch.full((1, 3, 7, 9), 0.9, requires_grad=True)
        specular_latents = torch.randn(1, 16, 7, 9, requires_grad=True)
        out = decoder(base, specular_latents, torch.randn_like(base))
        out['hdr'].square().mean().backward()  # final K=3 output only
        for parameter in [base, specular_latents, *decoder.parameters()]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)
        target = torch.full_like(base, 0.2)
        target[..., 0] = 1
        pred = dict(ldr=target.clone(), delta_ev_steps=[torch.full_like(base, 0.1), torch.full_like(base, 0.3)])
        losses = hdr_loss(pred, target)
        self.assertAlmostEqual(float(losses['regularization']), 0.2*8/9, places=6)

    def test_recurrent_checkpoint_exact_inference_and_config_validation(self):
        torch.manual_seed(16)
        model = make_model()
        decoder = RecurrentLogEVDecoder(16, 8)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
        base, latent, rays = torch.rand(1, 3, 7, 9), torch.rand(1, 16, 7, 9), torch.randn(1, 3, 7, 9)
        decoder(base, latent, rays)['hdr'].mean().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'recurrent.pt'
            save_checkpoint(path, model, decoder, optimizer, 1,
                            dict(decoder_type='recurrent_logev', recurrent_steps=3, max_step_ev=2.0))
            _, restored, _, saved = load_checkpoint(path, 'cpu', training=True)
            for expected, actual in zip(decoder(base, latent, rays)['hdr_steps'], restored(base, latent, rays)['hdr_steps']):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            saved['config']['recurrent_steps'] = 1
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, 'recurrent_steps'):
                load_checkpoint(path, 'cpu')

    def test_decoder_shapes_nonnegative_view_dependence_and_gradients(self):
        torch.manual_seed(4)
        decoder = SpecularDecoder(16, 12, 3)
        latent = torch.randn(2, 16, 7, 9, requires_grad=True)
        rays = torch.tensor([[0., 0., 1.], [0., 1., 0.]])
        out = decoder(latent, rays)
        self.assertEqual(out.shape, (2, 3, 7, 9))
        self.assertTrue((out > 0).all())
        out.sum().backward()
        self.assertGreater(latent.grad.norm().item(), 0)
        self.assertGreater(decoder.head.weight.grad.norm().item(), 0)
        self.assertFalse(torch.equal(decoder(latent[:1], rays[:1]), decoder(latent[:1], rays[1:])))

    def test_mask_and_clamp_gradient(self):
        target = torch.tensor([[[[0.2, 1.]], [[0.2, 0.2]], [[0.2, 0.2]]]])
        specular = torch.full_like(target, 0.5, requires_grad=True)
        pred = {"ldr": target.clone(), "specular": specular}
        losses = hdr_loss(pred, target, alpha=0.05)
        self.assertAlmostEqual(losses["regularization"].item(), 0.25)
        self.assertAlmostEqual(losses["total"].item(), 0.0125, places=6)
        losses["total"].backward()
        self.assertTrue((specular.grad[..., 0] > 0).all())
        self.assertTrue((specular.grad[..., 1] == 0).all())
        value = torch.tensor([0.5, 1.5], requires_grad=True)
        value.clamp(0, 1).sum().backward()
        torch.testing.assert_close(value.grad, torch.tensor([1., 0.]))
        self.assertAlmostEqual(ssim(target, target).item(), 1, places=6)

    def test_rays_and_color_round_trip(self):
        camera = make_camera()
        rays = camera.rays()
        torch.testing.assert_close(rays.norm(dim=1), torch.ones(1, 24, 24))
        self.assertGreater(rays[0, 0, 12, 12].item(), 0)
        self.assertGreater(rays[0, 1, 12, 12].item(), 0)
        torch.testing.assert_close(camera.center, torch.zeros(3))
        x = torch.linspace(0, 1, 100)
        torch.testing.assert_close(linear_to_srgb(srgb_to_linear(x)), x)

    def test_topology_and_adam_state_before_and_after_first_step(self):
        for initialize_adam in (False, True):
            with self.subTest(adam=initialize_adam):
                model = make_model()
                with torch.no_grad():
                    model._specular_latents.copy_(torch.arange(3.)[:, None].expand(3, 16))
                    model._scaling.fill_(-8)
                if initialize_adam:
                    sum(p.square().sum() for p in model.parameters()).backward()
                    model.optimizer.step()
                    model.optimizer.zero_grad(set_to_none=True)
                before = model._specular_latents.detach().clone()
                old_moment = (model.optimizer.state[model._specular_latents]["exp_avg"].clone()
                              if initialize_adam else None)
                model.densify_and_clone(torch.tensor([1., 0., 0.]), 0.5, 1.)
                self.assertEqual(len(model.get_xyz), 4)
                torch.testing.assert_close(model._specular_latents[-1], before[0])
                if initialize_adam:
                    state = model.optimizer.state[model._specular_latents]["exp_avg"]
                    torch.testing.assert_close(state[:3], old_moment)
                    self.assertEqual(state[-1].abs().sum().item(), 0)
                with torch.no_grad():
                    model._scaling[1].fill_(-1)
                model.densify_and_split(torch.tensor([0., 1., 0., 0.]), 0.5, 1.)
                self.assertEqual(len(model.get_xyz), 5)
                torch.testing.assert_close(model._specular_latents[-2:], before[1].expand(2, 16))
                model.prune_points(torch.tensor([False, True, False, False, False]))
                self.assertEqual(len(model.get_xyz), 4)
                for group in model.optimizer.param_groups:
                    parameter = group["params"][0]
                    self.assertEqual(parameter.shape[0], 4)
                    self.assertIs(parameter, getattr(model, model.fields[group["name"]]))
                    if initialize_adam:
                        self.assertEqual(model.optimizer.state[parameter]["exp_avg"].shape, parameter.shape)
                sum(p.square().sum() for p in model.parameters()).backward()
                model.optimizer.step()
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_prune_guard_and_point_budget(self):
        model = make_model()
        with torch.no_grad():
            model._scaling.fill_(-8)
        model.densify_and_clone(torch.ones(3), 0, 1, max_points=4)
        self.assertEqual(len(model.get_xyz), 4)
        model.prune_points(torch.ones(4, dtype=torch.bool))
        self.assertEqual(len(model.get_xyz), 1)
        model.reset_opacity()  # valid even before Adam state initialization
        self.assertLessEqual(model.get_opacity.max().item(), 0.010001)

    def test_ply_and_checkpoint_round_trip_and_rng(self):
        model = make_model()
        model.oneupSHdegree()
        decoder = SpecularDecoder(hidden_dim=8)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
        for module, opt in ((model, model.optimizer), (decoder, optimizer)):
            sum(p.square().sum() for p in module.parameters()).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            model.save_ply(path/"cloud.ply")
            other = GaussianModel(device="cpu")
            other.load_ply(path/"cloud.ply")
            for a, b in zip(model.parameters(), other.parameters()):
                torch.testing.assert_close(a, b)
            save_checkpoint(path/"model.pt", model, decoder, optimizer, 7, {"decoder_lr": 1e-3})
            expected = (random.random(), np.random.rand(), torch.rand(2))
            restored, dec, opt, saved = load_checkpoint(path/"model.pt", "cpu", True, True)
            actual = (random.random(), np.random.rand(), torch.rand(2))
            self.assertEqual(expected[:2], actual[:2])
            torch.testing.assert_close(expected[2], actual[2])
            self.assertEqual(saved["step"], 7)
            for a, b in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b)
            # Identical next update proves both Adam optimizers survived serialization.
            for original, loaded, original_opt, loaded_opt in (
                    (model, restored, model.optimizer, restored.optimizer), (decoder, dec, optimizer, opt)):
                for module, optim in ((original, original_opt), (loaded, loaded_opt)):
                    sum(p.square().sum() for p in module.parameters()).backward()
                    optim.step()
                for a, b in zip(original.parameters(), loaded.parameters()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_colmap_text_loading_and_holdout(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sparse = root/"sparse"/"0"
            sparse.mkdir(parents=True)
            (root/"images").mkdir()
            (sparse/"cameras.txt").write_text("1 PINHOLE 16 12 20 20 8 6\n")
            (sparse/"images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 0.1 0 0 1 b.png\n\n")
            (sparse/"points3D.txt").write_text("1 0 0 2 128 128 128 0\n")
            for name in ("a.png", "b.png"):
                Image.new("RGB", (16, 12), (128, 128, 128)).save(root/"images"/name)
            scene = SceneDataset(root, max_dimension=8, eval_every=2)
            self.assertEqual((len(scene.train), len(scene.test)), (1, 1))
            self.assertEqual(scene.target(scene.train[0], "cpu").shape, (1, 3, 6, 8))
            self.assertEqual(scene.train[0].camera.intrinsics[0, 0].item(), 10)

    def test_blender_camera_conversion_and_linear_alpha(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (8, 6), (255, 255, 255, 128)).save(root/"view.png")
            meta = {"camera_angle_x": 0.7, "frames": [
                {"file_path": "./view", "transform_matrix": np.eye(4).tolist()}]}
            (root/"transforms_train.json").write_text(json.dumps(meta))
            scene = SceneDataset(root, initial_points=10)
            self.assertEqual(len(scene.points), 10)
            torch.testing.assert_close(scene.train[0].camera.world_to_camera.diag(), torch.tensor([1., -1., -1., 1.]))
            target = scene.target(scene.train[0], "cpu")
            torch.testing.assert_close(target, torch.full_like(target, 128/255))
            self.assertTrue((scene.train[0].camera.rays()[:, 2] < 0).all())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaTests(unittest.TestCase):
    def test_recurrent_final_step_reaches_gaussian_geometry_and_latents(self):
        from hdr_nvs.renderer import render
        torch.manual_seed(17)
        model = make_model('cuda')
        with torch.no_grad():
            # The sharper mask intentionally suppresses dark pixels. Include
            # bright covered pixels so this tests active recurrent gradients.
            model._opacity.fill_(3)
            model._scaling.fill_(-1.5)
            model._features_dc.add_(1.5)
            model._scaling[:, 0] -= 0.5
            model._specular_latents.normal_(0, 0.1)
        decoder = RecurrentLogEVDecoder(16, 8).cuda()
        prediction = render(make_camera('cuda'), model, decoder)
        prediction['base'].retain_grad()
        prediction['hdr_steps'][-1].square().mean().backward()
        for name in ('_xyz', '_scaling', '_rotation', '_opacity', '_features_dc', '_specular_latents'):
            grad = getattr(model, name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.norm().item(), 0, name)
        self.assertGreater(prediction['base'].grad.norm().item(), 0)
        for parameter in decoder.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)

    def test_sh_basis_matches_gsplat(self):
        from gsplat.cuda._wrapper import spherical_harmonics
        torch.manual_seed(10)
        directions = torch.nn.functional.normalize(torch.randn(12, 3, device="cuda"), dim=-1)
        coefficients = torch.randn(12, 16, 3, device="cuda")
        for degree in range(4):
            torch.testing.assert_close(eval_sh(degree, coefficients, directions),
                                       spherical_harmonics(degree, directions, coefficients),
                                       rtol=1e-5, atol=1e-6)

    def test_multichannel_rgb_parity_and_geometry_gradients(self):
        from gsplat import rasterization
        from hdr_nvs.renderer import render
        for channels in (16, 32):
            with self.subTest(latent_dim=channels):
                torch.manual_seed(8)
                model = make_model("cuda", channels)
                with torch.no_grad():
                    model._scaling[:, 0] -= 0.5  # anisotropy gives meaningful rotation gradients
                    model._specular_latents.normal_(0, 0.1)
                decoder = SpecularDecoder(channels, 8).cuda()
                camera = make_camera("cuda")
                out = render(camera, model, decoder)
                self.assertEqual(out["latent"].shape, (1, channels, 24, 24))
                directions = torch.nn.functional.normalize(model.get_xyz-camera.center, dim=-1)
                rgb = (eval_sh(0, model.get_features, directions)+0.5).clamp_min(0)
                direct, _, _ = rasterization(model.get_xyz, model.get_rotation, model.get_scaling,
                                             model.get_opacity[:, 0], rgb, camera.world_to_camera[None],
                                             camera.intrinsics[None], 24, 24, packed=False)
                torch.testing.assert_close(out["base"], direct.permute(0, 3, 1, 2))
                losses = hdr_loss(out, torch.rand_like(out["ldr"])*0.8)
                losses["total"].backward()
                for attr in ("_xyz", "_features_dc", "_scaling", "_rotation", "_opacity", "_specular_latents"):
                    grad = getattr(model, attr).grad
                    self.assertIsNotNone(grad, attr)
                    self.assertTrue(torch.isfinite(grad).all(), attr)
                    self.assertGreater(grad.abs().sum().item(), 0, attr)
                self.assertIsNotNone(out["info"]["means2d"].grad)
                self.assertGreater(decoder.head.weight.grad.norm().item(), 0)

    def test_synthetic_multiview_joint_training_and_hdr_export(self):
        from hdr_nvs.renderer import render
        torch.manual_seed(5)
        teacher = make_model("cuda")
        with torch.no_grad():
            teacher._opacity.fill_(3)
            teacher._scaling.fill_(-1.8)
            teacher._features_dc.add_(0.8)
        teacher_decoder = SpecularDecoder(16, 8, initial_residual=0.08).cuda()
        cameras = [make_camera("cuda", shift=s, size=24) for s in (-0.15, 0, 0.15)]
        with torch.no_grad():
            targets = [render(c, teacher, teacher_decoder)["ldr"].detach() for c in cameras]
        student = make_model("cuda")
        decoder = SpecularDecoder(16, 8).cuda()
        student.training_setup(OptimizationConfig(position_lr_init=0.001, feature_lr=0.03,
                                                 scaling_lr=0.02, max_steps=100))
        opt = torch.optim.Adam(decoder.parameters(), lr=0.003)
        initial = None
        for step in range(90):
            index = step % len(cameras)
            out = render(cameras[index], student, decoder)
            loss = hdr_loss(out, targets[index])["total"]
            if initial is None:
                initial = loss.item()
            loss.backward()
            student.optimizer.step()
            opt.step()
            student.optimizer.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
        self.assertLess(loss.item(), initial*0.55)
        print(f"\nSynthetic multiview: initial={initial:.6f}, final={loss.item():.6f}")
        # Explicitly exercise >1 HDR values and checkpoint rendering on a novel camera.
        with torch.no_grad():
            decoder.head.weight.zero_()
            decoder.head.bias.fill_(2)
            novel = render(make_camera("cuda", shift=0.07), student, decoder)
        self.assertGreater(novel["hdr"].max().item(), 1)
        self.assertLessEqual(novel["ldr"].max().item(), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"checkpoint.pt"
            save_checkpoint(path, student, decoder, opt, 90, {"decoder_lr": 0.003})
            g, d, _, _ = load_checkpoint(path)
            with torch.no_grad():
                recovered = render(make_camera("cuda", shift=0.07), g, d)
            torch.testing.assert_close(novel["hdr"], recovered["hdr"], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
