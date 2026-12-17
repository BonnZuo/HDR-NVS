"""Shared training/inference rules for decoder warmup."""


def freeze_base_gaussians(model):
    """Freeze actual leaves and clear momentum-driven gradients; retain latent training."""
    for name, attr in model.fields.items():
        parameter = getattr(model, attr)
        trainable = name in (('gain_dc', 'gain_rest') if model.color_mode == 'dual_sh_gain' else ('specular_latents',))
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None


def base_frozen_at(step, config):
    boundary = config.get('freeze_base_after_step', 0)
    return config.get('freeze_base_gs', False) or (boundary > 0 and step > boundary)


def update_training_learning_rates(model, decoder_optimizer, step, config):
    """Keep frozen base param-group metadata fixed; schedule newly active leaves.

    Legacy decoder learning rates remain constant. Auto-freeze opts into a
    decoder exponential decay by 10x over its active (post-warmup) steps.
    """
    c = model.optimization_config
    freeze_until = max(config.get('stage1_steps', 0), config.get('decoder_warmup_steps', 0))
    if not base_frozen_at(step, config):
        model.update_learning_rate(step)
    if freeze_until or base_frozen_at(step, config):
        progress = min(max((step-freeze_until)/max(c.max_steps-freeze_until, 1), 0), 1)
        for group in model.optimizer.param_groups:
            if group['name'] == 'specular_latents':
                group['lr'] = c.latent_lr_init*(c.latent_lr_final/c.latent_lr_init)**progress
    if config.get('freeze_base_after_step', 0):
        progress = min(max((step-freeze_until)/max(c.max_steps-freeze_until, 1), 0), 1)
        initial = config.get('decoder_lr_initial', config.get('decoder_lr', 1e-3))
        for group in decoder_optimizer.param_groups:
            group['lr'] = initial*.1**progress


def should_increase_sh(step, model, decoder_active, config):
    return (not base_frozen_at(step, config) and step % 1000 == 0 and
            (config.get('freeze_base_after_step', 0) > 0 or decoder_active or model.active_sh_degree < 1))


def decoder_enabled(step, config):
    return step > max(config.get('stage1_steps', 0), config.get('decoder_warmup_steps', 0))


def apply_decoder_warmup(model, decoder, step, warmup_steps):
    """Freeze actual leaves, also after densification creates new Parameters.

    With warmup=0 this is a no-op, preserving existing stage-1/other modes.
    Optimizers must still skip decoder.step() while this returns True.
    """
    warming = step <= warmup_steps
    if warmup_steps:
        model._specular_latents.requires_grad_(not warming)
        decoder.requires_grad_(not warming)
        if warming:
            model._specular_latents.grad = None
            decoder.zero_grad(set_to_none=True)
    return warming
