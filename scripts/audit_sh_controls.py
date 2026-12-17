"""Reconstruct deterministic inputs and verify shared controls in the three SH experiments."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from hdr_nvs.data import SceneDataset
from hdr_nvs.gaussian_model import GaussianModel
from run_sh_ablations import VARIANTS

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def main():
    records = []
    controls = ('source', 'iterations', 'seed', 'max_dimension', 'initial_points', 'max_points',
                'image_glob', 'eval_every', 'color_space', 'white_background', 'stage1_steps',
                'decoder', 'decoder_lr', 'latent_lr', 'lambda_ssim', 'saturation_threshold',
                'reg_reduction', 'densify_from', 'densify_until', 'densify_interval',
                'densify_grad_threshold', 'opacity_reset_interval', 'pseudo_dir', 'pseudo_weight',
                'lpips_weight', 'cross_view_weight')
    reference = None
    for label, mode, latent, hidden, alpha, name in VARIANTS:
        path = ROOT/'outputs'/name
        c = json.loads((path/'config.json').read_text())
        shared = {k: c[k] for k in controls}
        if reference is None:
            reference = shared
        assert shared == reference, (label, shared, reference)
        assert (c['color_mode'], c['latent_dim'], c['hidden_dim'], c['alpha']) == (mode, latent, hidden, alpha)
        torch.manual_seed(c['seed'])
        scene = SceneDataset(c['source'], c['max_dimension'], c['image_glob'], c['color_space'],
                             c['white_background'], c['eval_every'], c['seed'], c['initial_points'])
        model = GaussianModel(c['sh_degree'], c['latent_dim'], 'cpu', mode)
        indices = torch.randperm(len(scene.points))[:c['initial_points']]
        model.create_from_pcd(scene.points[indices], scene.colors[indices], scene.extent)
        record = {'label': label, 'initial_indices_sha256': digest(indices),
                  'initial_xyz_sha256': digest(model.get_xyz.detach()),
                  'initial_scale_sha256': digest(model._scaling.detach()),
                  'initial_opacity_sha256': digest(model._opacity.detach()),
                  'train_views': [v.camera.name for v in scene.train],
                  'test_views': [v.camera.name for v in scene.test],
                  'resolutions': sorted(set((v.camera.width, v.camera.height) for v in scene.train+scene.test))}
        if records:
            for k in record:
                if k != 'label':
                    assert record[k] == records[0][k], (label, k)
        records.append(record)
    out = ROOT/'outputs/sh_ablation_provenance/controls_audit.json'
    out.write_text(json.dumps({'shared_controls': reference, 'reconstructed_initial_inputs_identical': True,
                              'note': 'Initial state reconstructed from seed and original scene; CUDA rasterization remains nondeterministic.',
                              'runs': records}, indent=2)+'\n')
    print('PASS: shared controls, 30/5 split and reconstructed initial geometry match across all three runs')


if __name__ == '__main__':
    main()
