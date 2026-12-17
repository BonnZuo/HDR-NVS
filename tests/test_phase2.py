import tempfile
import unittest
from pathlib import Path

import torch
from hdr_nvs.decoder import build_decoder
from hdr_nvs.phase2 import pseudo_losses
from hdr_nvs.checkpoint import save_checkpoint, load_checkpoint
from test_core import make_model, make_camera

torch.set_num_threads(2)


class Phase2Tests(unittest.TestCase):
    def test_pseudo_mask_only_and_detached_base(self):
        base = torch.full((1,3,4,4), 0.4, requires_grad=True)
        spec = torch.full((1,3,4,4), 0.2, requires_grad=True)
        target = torch.full((1,3,4,4), 0.3)
        target[:,:,1,1] = 1
        pseudo = torch.full_like(target, 2.)
        l1, lp = pseudo_losses({'base':base,'specular':spec},target,pseudo,0.9)
        l1.backward()
        self.assertIsNone(base.grad)
        self.assertNotEqual(spec.grad[0,0,1,1].item(), 0)
        spec.grad[:,:,1,1] = 0
        self.assertEqual(spec.grad.abs().sum().item(), 0)
        self.assertEqual(lp.item(), 0)

    def test_decoder_variants_latent_zero_and_checkpoint(self):
        for architecture in ('cnn','vae','cvae','unet'):
            with self.subTest(architecture=architecture):
                decoder = build_decoder(architecture, latent_dim=0, hidden_dim=8)
                latent = torch.empty(1,0,17,19)
                base = torch.rand(1,3,17,19)
                rays = torch.rand(1,3,17,19)
                pseudo = torch.rand_like(base)*2
                out = decoder(latent,rays,base=base,posterior_target=pseudo)
                self.assertEqual(out.shape,base.shape)
                self.assertTrue((out>0).all())
                loss = out.mean()
                if architecture in ('vae','cvae'):
                    self.assertGreater(decoder.kl_loss.item(),0)
                    loss = loss+decoder.kl_loss
                loss.backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in decoder.parameters()))
                model = make_model(latent_dim=0)
                optim = torch.optim.Adam(decoder.parameters())
                with tempfile.TemporaryDirectory() as d:
                    file=Path(d)/'test.pt'
                    save_checkpoint(file,model,decoder,optim,1,{'decoder_lr':0.001})
                    _,restored,_,_=load_checkpoint(file,'cpu')
                    decoder.eval()
                    with torch.no_grad():
                        a=decoder(latent,rays,base=base)
                        b=restored(latent,rays,base=base)
                    torch.testing.assert_close(a,b,rtol=0,atol=0)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class Phase2CudaTests(unittest.TestCase):
    def test_cross_view_visibility_gating_and_gradient(self):
        from hdr_nvs.renderer import render
        from hdr_nvs.phase2 import cross_view_loss
        g=make_model('cuda')
        with torch.no_grad():
            g._opacity.fill_(3)
            g._scaling.fill_(-1.5)
        d=build_decoder('cnn',latent_dim=16,hidden_dim=8).cuda()
        a=make_camera('cuda');b=make_camera('cuda',shift=0.02)
        target_a=torch.ones(1,3,24,24,device='cuda')
        target_b=torch.full_like(target_a,0.6)
        out=render(a,g,d,with_depth=True)
        loss,count=cross_view_loss(g,d,a,target_a,out,b,target_b,[0,0,0],.9)
        self.assertGreater(count,0)
        loss.backward()
        self.assertGreater(g._features_dc.grad.abs().sum().item(),0)
        loss,count=cross_view_loss(g,d,a,target_a,out,b,torch.ones_like(target_b),[0,0,0],.9)
        self.assertEqual(count,0)
        self.assertEqual(loss.item(),0)

    def test_freeze_and_unfreeze_optimizer_state(self):
        from hdr_nvs.renderer import render
        g=make_model('cuda')
        d=build_decoder('cnn',latent_dim=16,hidden_dim=8).cuda()
        initial=[p.detach().clone() for p in d.parameters()]
        camera=make_camera('cuda')
        output=render(camera,g,d,enable_specular=False)
        output['ldr'].mean().backward()
        g._specular_latents.grad=None
        g.optimizer.step()
        self.assertNotIn(g._specular_latents,g.optimizer.state)
        self.assertEqual(g._specular_latents.abs().sum().item(),0)
        for a,b in zip(initial,d.parameters()): torch.testing.assert_close(a,b)
        g.optimizer.zero_grad(set_to_none=True)
        output=render(camera,g,d,enable_specular=True)
        output['ldr'].mean().backward()
        self.assertGreater(g._specular_latents.grad.abs().sum().item(),0)
        g.optimizer.step()
        self.assertEqual(g.optimizer.state[g._specular_latents]['step'].item(),1)


if __name__ == '__main__':
    unittest.main()
