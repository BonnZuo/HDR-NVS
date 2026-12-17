from pathlib import Path
import random

import numpy as np
import torch

from .decoder import build_decoder
from .gaussian_model import GaussianModel


DISTILL_FIX_DEFAULTS = dict(distill_mask_mode='pixel_any', channel_sat_threshold=.985,
    base_upper_weight=0., detach_base_in_distill=False, freeze_base_gs=False,
    prior_target_mode='native_steps', progressive_caps=[1.5, 3.0])

TWOSTAGE_DEFAULTS = dict(freeze_base_after_step=0)


def normalize_checkpoint_config(saved):
    """Upgrade v1 metadata in memory, without rewriting the checkpoint file."""
    config, dc = saved['config'], saved['decoder_config']
    for key, value in TWOSTAGE_DEFAULTS.items():
        config.setdefault(key, value)
    if not isinstance(config['freeze_base_after_step'], int) or config['freeze_base_after_step'] < 0:
        raise ValueError('Invalid checkpoint freeze_base_after_step')
    config.setdefault('soft_mask_mode', dc.get('soft_mask_mode', 'pixel_max'))
    if config['soft_mask_mode'] not in ('pixel_max', 'channel'):
        raise ValueError('Invalid checkpoint soft_mask_mode')
    for key, value in DISTILL_FIX_DEFAULTS.items():
        config.setdefault(key, list(value) if isinstance(value, list) else value)
    for key, value in dict(prior_dir=None, prior_mode='stepwise', distill_weight=.1,
                           step_weights=[.2, .3, .5], consensus_start_step=2000,
                           consensus_gamma=1.5).items():
        config.setdefault(key, value)
    config.setdefault('decoder_warmup_steps', 0)
    if not isinstance(config['decoder_warmup_steps'], int) or config['decoder_warmup_steps'] < 0:
        raise ValueError('Invalid checkpoint decoder_warmup_steps')
    if dc.get('architecture') == 'recurrent_logev':
        dc.setdefault('soft_mask_mode', 'pixel_max')
        dc.setdefault('soft_mask_threshold', dc.get('sat_threshold', 0.85))
        dc.setdefault('soft_mask_sharpness', 10.0)
        dc.setdefault('sat_threshold', dc['soft_mask_threshold'])
        if dc['sat_threshold'] != dc['soft_mask_threshold']:
            raise ValueError('Checkpoint decoder configuration differs at soft_mask_threshold')
        config.setdefault('soft_mask_threshold', dc['soft_mask_threshold'])
        config.setdefault('soft_mask_sharpness', dc['soft_mask_sharpness'])
        fields = {'decoder_type': 'architecture', 'decoder': 'architecture',
                  'recurrent_steps': 'steps', 'max_step_ev': 'max_step_ev',
                  'soft_sat_threshold': 'sat_threshold', 'latent_dim': 'latent_dim',
                  'hidden_dim': 'hidden_dim', 'soft_mask_threshold': 'soft_mask_threshold',
                  'soft_mask_sharpness': 'soft_mask_sharpness', 'soft_mask_mode': 'soft_mask_mode'}
        for key, decoder_key in fields.items():
            if key in config and config[key] != dc[decoder_key]:
                raise ValueError(f'Checkpoint decoder configuration differs at {key}')
    if dc.get('architecture') == 'lree_1ev':
        defaults = dict(soft_mask_threshold=.90, soft_mask_sharpness=40.,
                        soft_mask_mode='channel', max_step_ev=1., steps=3)
        for key, value in defaults.items():
            dc.setdefault(key, value)
        # This architecture is new: its mandatory physical limits must also
        # survive metadata validation before loading any weights.
        if dc['max_step_ev'] != 1. or dc['soft_mask_mode'] != 'channel':
            raise ValueError('Invalid lree_1ev checkpoint exposure bound or mask mode')
        fields = dict(decoder_type='architecture', decoder='architecture',
                      recurrent_steps='steps', max_step_ev='max_step_ev',
                      latent_dim='latent_dim', hidden_dim='hidden_dim',
                      soft_mask_threshold='soft_mask_threshold',
                      soft_mask_sharpness='soft_mask_sharpness', soft_mask_mode='soft_mask_mode')
        # soft_mask_mode was filled above using decoder_config, so no old
        # checkpoint defaults are changed by this new branch.
        for key, decoder_key in fields.items():
            config.setdefault(key, dc[decoder_key])
            if config[key] != dc[decoder_key]:
                raise ValueError(f'Checkpoint decoder configuration differs at {key}')
    return saved


def save_checkpoint(path, model, decoder, decoder_optimizer, step, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "step": step, "config": dict(config), "gaussians": model.capture(),
               "decoder_config": dict(decoder.config), "decoder": decoder.state_dict(),
               "decoder_optimizer": decoder_optimizer.state_dict(),
               "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                       "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
    normalize_checkpoint_config(payload)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cuda", training=False, restore_rng=False):
    # These full training checkpoints contain Python/NumPy RNG state.
    # Load only checkpoints you trust (torch.load uses pickle).
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("version") != 1:
        raise ValueError("Unsupported checkpoint version")
    normalize_checkpoint_config(saved)
    g = saved["gaussians"]
    model = GaussianModel(g["sh_degree"], g["latent_dim"], device, g.get("color_mode", "sh_residual"))
    model.restore(g, training=training)
    decoder = build_decoder(**saved["decoder_config"]).to(device)
    decoder.load_state_dict(saved["decoder"])
    decoder.train(training)
    optimizer = None
    if training:
        optimizer = torch.optim.Adam(decoder.parameters(), lr=saved["config"].get("decoder_lr", 1e-3))
        optimizer.load_state_dict(saved["decoder_optimizer"])
    if restore_rng:
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"])
        if saved["rng"]["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    return model, decoder, optimizer, saved
