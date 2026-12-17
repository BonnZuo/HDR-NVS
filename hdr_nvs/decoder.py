import math

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                                   nn.LeakyReLU(0.1),
                                   nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return F.leaky_relu(x + self.convs(x), negative_slope=0.1)


class SpecularDecoder(nn.Module):
    """Deterministic decoder specified by the design (no encoder or KL term).

    Inputs: [B,C,H,W] latents and [B,3,H,W] world-space camera-to-scene rays.
    A [B,3] global viewing direction is also accepted and broadcast.
    """
    def __init__(self, latent_dim=16, hidden_dim=32, num_blocks=3, initial_residual=0.01):
        super().__init__()
        if latent_dim < 0 or min(hidden_dim, num_blocks) <= 0 or initial_residual <= 0:
            raise ValueError("Decoder dimensions and initial_residual must be positive")
        self.config = dict(latent_dim=latent_dim, hidden_dim=hidden_dim,
                           num_blocks=num_blocks, initial_residual=initial_residual)
        self.latent_dim = latent_dim
        self.input = nn.Conv2d((latent_dim if latent_dim else 3) + 3, hidden_dim, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(hidden_dim) for _ in range(num_blocks)))
        self.head = nn.Conv2d(hidden_dim, 3, 3, padding=1)
        # A small positive start avoids immediately saturating the LDR clamp.
        # Nonzero weights allow gradients to reach zero-initialized latents on step 1.
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(math.expm1(initial_residual)))

    def forward(self, latents, ray_directions, base=None, posterior_target=None):
        if latents.ndim != 4 or latents.shape[1] != self.latent_dim:
            raise ValueError(f"Expected [B,{self.latent_dim},H,W] latents")
        b, _, h, w = latents.shape
        if ray_directions.shape == (b, 3):
            ray_directions = ray_directions[:, :, None, None].expand(b, 3, h, w)
        if ray_directions.shape != (b, 3, h, w):
            raise ValueError("Ray directions must be [B,3] or [B,3,H,W]")
        if self.latent_dim == 0:
            if base is None or base.shape != (b, 3, h, w):
                raise ValueError("latent_dim=0 requires the rendered base RGB")
            latents = base
        x = torch.cat((latents, F.normalize(ray_directions, dim=1)), dim=1)
        return F.softplus(self.head(self.blocks(F.leaky_relu(self.input(x), 0.1))))


class UNetSpecularDecoder(nn.Module):
    def __init__(self, latent_dim=16, hidden_dim=32, **kwargs):
        super().__init__()
        self.config = dict(architecture='unet', latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.latent_dim = latent_dim
        d = latent_dim if latent_dim else 3
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1), nn.LeakyReLU(0.1),
                                 nn.Conv2d(b,b,3,padding=1), nn.LeakyReLU(0.1))
        self.enc1 = block(d+3, hidden_dim)
        self.enc2 = block(hidden_dim, hidden_dim*2)
        self.bottom = block(hidden_dim*2, hidden_dim*4)
        self.up2 = block(hidden_dim*6, hidden_dim*2)
        self.up1 = block(hidden_dim*3, hidden_dim)
        self.head = nn.Conv2d(hidden_dim,3,1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(math.expm1(0.01)))

    def forward(self, latents, ray_directions, base=None, posterior_target=None):
        if not self.latent_dim:
            latents = base
        x = torch.cat((latents, F.normalize(ray_directions,dim=1)),dim=1)
        a = self.enc1(x)
        b = self.enc2(F.avg_pool2d(a,2,ceil_mode=True))
        c = self.bottom(F.avg_pool2d(b,2,ceil_mode=True))
        c = F.interpolate(c, size=b.shape[-2:], mode='bilinear', align_corners=False)
        b = self.up2(torch.cat((b,c),dim=1))
        b = F.interpolate(b, size=a.shape[-2:], mode='bilinear', align_corners=False)
        return F.softplus(self.head(self.up1(torch.cat((a,b),dim=1))))


class VAESpecularDecoder(nn.Module):
    """Conditional VAE: q(z | latent, rays, pseudo HDR), unit Gaussian prior."""
    def __init__(self, latent_dim=16, hidden_dim=32, z_dim=8, **kwargs):
        super().__init__()
        self.config = dict(architecture='vae', latent_dim=latent_dim, hidden_dim=hidden_dim, z_dim=z_dim)
        self.latent_dim, self.z_dim = latent_dim, z_dim
        n = latent_dim if latent_dim else 3
        self.encoder = nn.Sequential(nn.Conv2d(n+6,hidden_dim,3,padding=1), nn.LeakyReLU(0.1),
                                     nn.Conv2d(hidden_dim,hidden_dim,3,padding=1), nn.LeakyReLU(0.1),
                                     nn.Conv2d(hidden_dim,2*z_dim,1))
        self.decoder = SpecularDecoder(n+z_dim,hidden_dim)
        self.kl_loss = None

    def forward(self, latents, ray_directions, base=None, posterior_target=None):
        if not self.latent_dim:
            latents = base
        if posterior_target is not None:
            q = self.encoder(torch.cat((latents, F.normalize(ray_directions,dim=1),
                                        torch.log1p(posterior_target.clamp_min(0))), dim=1))
            mu, logvar = q.chunk(2,dim=1)
            logvar = logvar.clamp(-10,10)
            z = mu+torch.exp(0.5*logvar)*torch.randn_like(mu)
            self.kl_loss = 0.5*(mu.square()+logvar.exp()-1-logvar).mean()
        else:
            z = latents.new_zeros(latents.shape[0],self.z_dim,*latents.shape[-2:])
            self.kl_loss = latents.new_zeros(())
        return self.decoder(torch.cat((latents,z),dim=1), ray_directions)


class ConditionalVAESpecularDecoder(VAESpecularDecoder):
    """Conditional prior p(z|features,rays), with posterior q(z|features,rays,HDR)."""
    def __init__(self, latent_dim=16, hidden_dim=32, z_dim=8, **kwargs):
        super().__init__(latent_dim, hidden_dim, z_dim)
        n = latent_dim if latent_dim else 3
        self.prior = nn.Sequential(nn.Conv2d(n+3,hidden_dim,3,padding=1), nn.LeakyReLU(0.1),
                                   nn.Conv2d(hidden_dim,2*z_dim,1))
        self.config['architecture'] = 'cvae'
        self.prior_output = None

    def forward(self, latents, ray_directions, base=None, posterior_target=None):
        if not self.latent_dim:
            latents = base
        rays = F.normalize(ray_directions,dim=1)
        pmu, plogvar = self.prior(torch.cat((latents,rays),dim=1)).chunk(2,dim=1)
        plogvar = plogvar.clamp(-10,10)
        self.prior_output = self.decoder(torch.cat((latents,pmu),dim=1),rays)
        if posterior_target is None:
            self.kl_loss = latents.new_zeros(())
            return self.prior_output
        mu, logvar = self.encoder(torch.cat((latents,rays,torch.log1p(posterior_target.clamp_min(0))),dim=1)).chunk(2,dim=1)
        logvar = logvar.clamp(-10,10)
        self.kl_loss = 0.5*(plogvar-logvar+(logvar.exp()+(mu-pmu).square())/plogvar.exp()-1).mean()
        z = mu+torch.exp(0.5*logvar)*torch.randn_like(mu)
        return self.decoder(torch.cat((latents,z),dim=1),rays)


class ConvGRUCell(nn.Module):
    """Shared 3x3 convolutional recurrent update, with seven image/ray inputs."""
    def __init__(self, input_dim=7, hidden_dim=32):
        super().__init__()
        self.z = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.r = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.candidate = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(self, x, h):
        hx = torch.cat((h, x), dim=1)
        z, r = torch.sigmoid(self.z(hx)), torch.sigmoid(self.r(hx))
        candidate = torch.tanh(self.candidate(torch.cat((r*h, x), dim=1)))
        return (1-z)*h + z*candidate


class RecurrentLogEVDecoder(nn.Module):
    """Nonnegative bounded natural-log exposure increments (not EV in stops).

    delta_ev_steps retains the design's public key; divide its values by ln(2)
    to obtain stops. Mask thresholds are in linear radiance units.
    """
    def __init__(self, latent_dim=16, hidden_dim=32, steps=3, max_step_ev=2.0,
                 sat_threshold=None, soft_mask_threshold: float = 0.89,
                 soft_mask_sharpness: float = 40.0, soft_mask_mode: str = 'pixel_max'):
        super().__init__()
        # Keep the former keyword/positional threshold usable. Old checkpoint
        # loading additionally supplies its original sharpness of 10 explicitly.
        if sat_threshold is not None:
            soft_mask_threshold = sat_threshold
        if min(latent_dim, hidden_dim, steps) <= 0 or not isinstance(steps, int):
            raise ValueError("Recurrent decoder dimensions and steps must be positive integers")
        if (not math.isfinite(max_step_ev) or max_step_ev <= 0
                or not math.isfinite(soft_mask_threshold) or soft_mask_threshold < 0
                or not math.isfinite(soft_mask_sharpness) or soft_mask_sharpness <= 0):
            raise ValueError("Invalid recurrent exposure bound or threshold")
        if max_step_ev*steps > 100:
            raise ValueError("Total exposure range must not exceed 100 EV")
        if soft_mask_mode not in ('pixel_max', 'channel'):
            raise ValueError('soft_mask_mode must be pixel_max or channel')
        self.config = dict(architecture='recurrent_logev', latent_dim=latent_dim,
                           hidden_dim=hidden_dim, steps=steps,
                           max_step_ev=max_step_ev, sat_threshold=soft_mask_threshold,
                           soft_mask_threshold=soft_mask_threshold,
                           soft_mask_sharpness=soft_mask_sharpness, soft_mask_mode=soft_mask_mode)
        self.latent_dim, self.steps = latent_dim, steps
        self.max_log_increment = max_step_ev*math.log(2)
        self.sat_threshold = self.soft_mask_threshold = soft_mask_threshold
        self.soft_mask_sharpness = soft_mask_sharpness
        self.soft_mask_mode = soft_mask_mode
        self.initial_state = nn.Conv2d(latent_dim, hidden_dim, 1)
        self.cell = ConvGRUCell(7, hidden_dim)
        self.head = nn.Conv2d(hidden_dim, 3, 3, padding=1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, -3.0)

    def forward(self, base_rgb, latent_map, view_rays):
        if latent_map.ndim != 4 or latent_map.shape[1] != self.latent_dim:
            raise ValueError(f"Expected [B,{self.latent_dim},H,W] latents")
        b, _, height, width = latent_map.shape
        shape = (b, 3, height, width)
        if base_rgb.shape != shape:
            raise ValueError("Base RGB and latent spatial dimensions must match")
        if view_rays.shape == (b, 3):
            view_rays = view_rays[:, :, None, None].expand(shape)
        if view_rays.shape != shape:
            raise ValueError("Ray directions must be [B,3] or [B,3,H,W]")
        rays = F.normalize(view_rays, dim=1)
        image = base_rgb.clamp_min(1e-4)
        hidden = self.initial_state(latent_map)
        images, increments, masks = [], [], []
        for _ in range(self.steps):
            brightness = image if self.soft_mask_mode == 'channel' else image.amax(dim=1, keepdim=True)
            mask = torch.sigmoid(self.soft_mask_sharpness*(brightness-self.soft_mask_threshold))
            # Keep the 7-channel cell/state-dict shape. Only RGB gain gating
            # uses all three channel masks; the cell sees one maximum mask.
            conditioning_mask = mask.amax(dim=1, keepdim=True) if self.soft_mask_mode == 'channel' else mask
            x = torch.cat((torch.log1p(image), conditioning_mask, rays), dim=1)
            hidden = self.cell(x, hidden)
            delta = self.max_log_increment*torch.sigmoid(self.head(hidden))
            image = image*torch.exp(delta*mask)
            images.append(image)
            increments.append(delta)
            masks.append(mask)
        return dict(hdr=image, hdr_steps=images, delta_ev_steps=increments, masks=masks)


class LatentLoopEVDecoder(nn.Module):
    """Shared +1-stop operator with exposure shifting and gated latent feedback.

    Public delta_ev_steps contains natural-log gains, as in recurrent_logev.
    The normalized conditioning image is I^(k)/2**k, never clipped or detached.
    """
    def __init__(self, latent_dim=16, hidden_dim=32, steps=3, max_step_ev=1.0,
                 soft_mask_threshold=.90, soft_mask_sharpness=40.,
                 soft_mask_mode='channel'):
        super().__init__()
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0
               for v in (latent_dim, hidden_dim, steps)):
            raise ValueError('LREE dimensions and steps must be positive integers')
        if max_step_ev != 1.0 or soft_mask_mode != 'channel':
            raise ValueError('lree_1ev requires max_step_ev=1 and channel soft masks')
        if (not math.isfinite(soft_mask_threshold) or soft_mask_threshold < 0
                or not math.isfinite(soft_mask_sharpness) or soft_mask_sharpness <= 0):
            raise ValueError('Invalid LREE soft mask parameters')
        if steps > 100:
            raise ValueError('Total exposure range must not exceed 100 EV')
        self.latent_dim, self.steps = latent_dim, steps
        self.max_log_increment = math.log(2)
        self.soft_mask_threshold = soft_mask_threshold
        self.soft_mask_sharpness = soft_mask_sharpness
        self.soft_mask_mode = soft_mask_mode
        self.config = dict(architecture='lree_1ev', latent_dim=latent_dim,
                           hidden_dim=hidden_dim, steps=steps, max_step_ev=1.0,
                           soft_mask_threshold=soft_mask_threshold,
                           soft_mask_sharpness=soft_mask_sharpness, soft_mask_mode='channel')
        groups = math.gcd(hidden_dim, 8)
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim+9, hidden_dim, 3, padding=1),
            nn.GroupNorm(groups, hidden_dim), nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(groups, hidden_dim), nn.SiLU(),
            nn.Conv2d(hidden_dim, 3, 3, padding=1))
        self.encoder = nn.Sequential(
            nn.Conv2d(latent_dim+6, hidden_dim, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden_dim, latent_dim, 3, padding=1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, base_rgb, latent_map, view_rays, infer_steps=None,
                return_latent_steps=False):
        if latent_map.ndim != 4 or latent_map.shape[1] != self.latent_dim:
            raise ValueError(f'Expected [B,{self.latent_dim},H,W] latents')
        b, _, height, width = latent_map.shape
        shape = (b, 3, height, width)
        if base_rgb.shape != shape:
            raise ValueError('Base RGB and latent spatial dimensions must match')
        if view_rays.shape == (b, 3):
            view_rays = view_rays[:, :, None, None].expand(shape)
        if view_rays.shape != shape:
            raise ValueError('Ray directions must be [B,3] or [B,3,H,W]')
        steps = self.steps if infer_steps is None else infer_steps
        if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 100:
            raise ValueError('infer_steps must be an integer in [1,100]')
        rays = F.normalize(view_rays, dim=1)
        image, normalized, latent = base_rgb, base_rgb, latent_map
        images, increments, masks, latent_steps = [], [], [], []
        for k in range(1, steps+1):
            mask = torch.sigmoid(self.soft_mask_sharpness*(normalized-self.soft_mask_threshold))
            raw = self.decoder(torch.cat((latent, normalized, mask, rays), dim=1))
            delta = self.max_log_increment*torch.sigmoid(raw)
            image = image*torch.exp(delta*mask)
            normalized = image/(2**k)
            residual = self.encoder(torch.cat((normalized, delta, latent), dim=1))
            latent = latent+mask.amax(dim=1, keepdim=True)*residual
            images.append(image)
            increments.append(delta)
            masks.append(mask)
            if return_latent_steps:
                latent_steps.append(latent)
        result = dict(hdr=image, I_hdr=image, hdr_steps=images,
                      delta_ev_steps=increments, masks=masks, soft_masks=masks)
        if return_latent_steps:
            result['latent_steps'] = latent_steps
        return result


def build_decoder(architecture='cnn', **kwargs):
    classes = {'cnn': SpecularDecoder, 'unet': UNetSpecularDecoder, 'vae': VAESpecularDecoder,
               'cvae': ConditionalVAESpecularDecoder, 'recurrent_logev': RecurrentLogEVDecoder,
               'lree_1ev': LatentLoopEVDecoder}
    if architecture not in classes:
        raise ValueError(f'Unknown decoder architecture: {architecture}')
    decoder = classes[architecture](**kwargs)
    if architecture == 'cnn':
        decoder.config['architecture'] = 'cnn'
    return decoder
