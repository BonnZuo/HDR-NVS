"""Render a shared 96-frame path; use vanilla geometry for one common warp mask."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F
from hdr_nvs.camera import Camera
from hdr_nvs.checkpoint import load_checkpoint
from hdr_nvs.data import SceneDataset, linear_to_srgb
from hdr_nvs.renderer import render
from hdr_nvs.postprocess import RecurrentHDRPostprocessor

METHODS = [('vanilla_3dgs', 'Vanilla 3DGS'), ('offline_2d_to_3d', '2D-to-3D (Offline)'),
           ('postproc_3d_to_2d', '3D-to-2D (Post-Proc)'), ('dual_sh_gain', 'Dual-SH (PriorGS-style)'),
           ('ours_lree_1ev', 'Ours (LREE +1 EV)')]


def grid_and_mask(a, b, ca, cb):
    h, w = ca.height, ca.width
    device = a['depth'].device
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    pixels = torch.stack((x+.5, y+.5, torch.ones_like(x)), -1).float()
    ca, cb = ca.to(device), cb.to(device)
    xyz = (pixels@torch.linalg.inv(ca.intrinsics).T)*a['depth'][0, 0, :, :, None]
    c2w = torch.linalg.inv(ca.world_to_camera)
    world = xyz@c2w[:3, :3].T+c2w[:3, 3]
    nextxyz = world@cb.world_to_camera[:3, :3].T+cb.world_to_camera[:3, 3]
    proj = nextxyz@cb.intrinsics.T
    xy = proj[..., :2]/proj[..., 2:].clamp_min(1e-6)
    grid = torch.stack((2*xy[..., 0]/w-1, 2*xy[..., 1]/h-1), -1)[None]
    depth = F.grid_sample(b['depth'], grid, align_corners=False)[0, 0]
    alpha = F.grid_sample(b['alpha'], grid, align_corners=False)[0, 0]
    valid = (a['alpha'][0, 0]>.5)&(alpha>.5)&(nextxyz[..., 2]>0)
    valid &= (depth-nextxyz[..., 2]).abs()<nextxyz[..., 2].abs()*.05
    valid &= (xy[..., 0]>=0)&(xy[..., 0]<w)&(xy[..., 1]>=0)&(xy[..., 1]<h)
    return grid, valid


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True, choices=['chair_exp4', 'bear_exp4'])
    p.add_argument('--output', default='outputs/baseline_compare_15k_report')
    args = p.parse_args()
    root = Path('outputs/baseline_compare_15k')/args.scene
    models = {}
    for slug, _ in METHODS:
        if slug != 'postproc_3d_to_2d':
            models[slug] = load_checkpoint(root/slug/'checkpoint_015000.pt')
            if models[slug][3]['config'].get('baseline_supervision'):
                models[slug][1].cpu()
    config = models['vanilla_3dgs'][3]['config']
    scene = SceneDataset(config['source'], 400, config['image_glob'], config['color_space'],
                         config['white_background'], config['eval_every'], config['seed'], config['initial_points'])
    a, b = min(combinations([v.camera for v in scene.test], 2), key=lambda pair: float((pair[0].center-pair[1].center).norm()))
    matrices = [torch.linalg.inv(c.world_to_camera).numpy() for c in (a, b)]
    rotation = Slerp([0, 1], Rotation.from_matrix(np.stack([m[:3, :3] for m in matrices])))
    post = RecurrentHDRPostprocessor.load()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(output/f'trajectory_compare_{args.scene}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 24, (a.width*4, a.height))
    if not video.isOpened():
        raise RuntimeError('Cannot create video')
    previous, previous_camera = None, None
    rows = {slug: [] for slug, _ in METHODS}
    for index in range(96):
        t = index/95
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rotation([t]).as_matrix()[0]
        pose[:3, 3] = (1-t)*matrices[0][:3, 3]+t*matrices[1][:3, 3]
        camera = Camera(torch.from_numpy(np.linalg.inv(pose)), a.intrinsics*(1-t)+b.intrinsics*t, a.width, a.height, str(index))
        frames = {}
        for slug, _ in METHODS:
            if slug == 'postproc_3d_to_2d':
                ldr = frames['vanilla_3dgs']['ldr']
                torch.manual_seed(index)
                hdr = post(ldr)
                frames[slug] = {'hdr': hdr}
                continue
            model, decoder, _, saved = models[slug]
            cfg = saved['config']
            frames[slug] = render(camera, model, decoder, [1, 1, 1] if cfg['white_background'] else [0, 0, 0],
                                  with_depth=slug == 'vanilla_3dgs', enable_specular=not bool(cfg.get('baseline_supervision')))
        if previous is not None:
            grid, valid = grid_and_mask(previous['vanilla_3dgs'], frames['vanilla_3dgs'], previous_camera, camera)
            for slug, _ in METHODS:
                old = torch.log1p(previous[slug]['hdr'].clamp_min(0))
                new = torch.log1p(frames[slug]['hdr'].clamp_min(0))
                residual = (old-F.grid_sample(new, grid, align_corners=False))[0].permute(1, 2, 0)[valid]
                if residual.numel():
                    rows[slug].append({'warp_l1': float(residual.abs().mean()),
                                       'flicker': float(residual.mean(dim=0).abs().mean()), 'valid_pixels': int(valid.sum())})
        panels = []
        for slug, label in METHODS[1:]:
            hdr = frames[slug]['hdr'].clamp_min(0)
            rgb = linear_to_srgb(hdr/(1+hdr))[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            panel = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(panel, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(panel, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
        video.write(np.concatenate(panels, axis=1))
        previous, previous_camera = frames, camera
        if index % 12 == 0:
            print(f'{args.scene}: {index+1}/96', flush=True)
    video.release()
    summary = {'frames': 96, 'fps': 24, 'cameras': [a.name, b.name],
               'common_mask': 'vanilla expected-depth reprojection, alpha > 0.5 and 5% depth agreement',
               'flicker_definition': 'mean across frame pairs of absolute spatial mean signed log-HDR warp residual, averaged over RGB',
               'methods': {label: {'warp_l1': float(np.mean([v['warp_l1'] for v in rows[slug]])),
                                   'flicker': float(np.mean([v['flicker'] for v in rows[slug]])),
                                   'valid_pairs': len(rows[slug])} for slug, label in METHODS}}
    (output/f'trajectory_metrics_{args.scene}.json').write_text(json.dumps(summary, indent=2)+'\n')

if __name__ == '__main__':
    main()
