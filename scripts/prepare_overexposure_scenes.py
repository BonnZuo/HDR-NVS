"""Select existing brighter LDR exposures and rebind immutable COLMAP cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch
from hdr_nvs.data import SceneDataset, linear_to_srgb

ROOT = Path(__file__).resolve().parents[1]


def scan(source):
    rows = []
    for path in sorted(Path(source).iterdir()):
        if not (path/'sparse').is_dir():
            continue
        scene = SceneDataset(path, 256, '*', seed=0, initial_points=5000)
        suffixes = sorted({v.camera.name.rsplit('_', 1)[-1] for v in scene.train})
        if len(suffixes) != 1:
            raise ValueError('Source metadata must register a single exposure')
        for exposure in range(5):
            views = []
            for split, observations in [('train', scene.train), ('test', scene.test)]:
                for obs in observations:
                    name = obs.camera.name.rsplit('_', 1)[0]+f'_{exposure}.png'
                    target = path/'images'/name
                    if not target.exists():
                        continue
                    ldr = scene.image(str(target), obs.camera.width, obs.camera.height)
                    mask = ldr >= .985
                    views.append(dict(split=split, view=name, image_path=str(target),
                        channel_fraction=float(mask.float().mean()), pixel_any_fraction=float(mask.any(1).float().mean()),
                        pixel_all_fraction=float(mask.all(1).float().mean()),
                        scale_anchor_fraction=float(((ldr >= .05) & (ldr <= .85)).all(1).float().mean())))
            if len(views) != len(scene.train)+len(scene.test):
                continue
            row = dict(scene=path.name, source=str(path), exposure_index=exposure, registered_exposure=suffixes[0],
                sfm_points=len(scene.points), train_views=len(scene.train), test_views=len(scene.test),
                exr_files=len(list((path/'exr').glob('*.exr'))), per_view=views)
            for split in ('train', 'test'):
                selected = [v for v in views if v['split'] == split]
                for key in ('channel_fraction', 'pixel_any_fraction', 'pixel_all_fraction', 'scale_anchor_fraction'):
                    row[f'{split}_{key}'] = float(np.mean([v[key] for v in selected]))
            rows.append(row)
        print('Scanned '+path.name, flush=True)
    return dict(threshold_linear=.985, max_dimension=256,
        selection_uses='training LDR saturation only; no held-out HDR',
        scenes=sorted(rows, key=lambda v: v['train_pixel_any_fraction'], reverse=True))


def rebind(source, destination, exposure):
    """Copy poses/points unchanged, rewriting only the variable-length image names."""
    destination.mkdir(parents=True)
    for filename in ('cameras.bin', 'points3D.bin'):
        shutil.copy2(source/filename, destination/filename)
    mapping = {}
    with (source/'images.bin').open('rb') as stream, (destination/'images.bin').open('wb') as output:
        header = stream.read(8); output.write(header)
        for _ in range(struct.unpack('<Q', header)[0]):
            fixed = stream.read(64)
            name = bytearray()
            while True:
                value = stream.read(1)
                if value == b'\0':
                    break
                if not value:
                    raise ValueError('Truncated COLMAP image name')
                name.extend(value)
            old = name.decode()
            new = old.rsplit('_', 1)[0]+f'_{exposure}.png'
            mapping[old] = new
            count = stream.read(8)
            tracks = stream.read(24*struct.unpack('<Q', count)[0])
            output.write(fixed); output.write(new.encode()+b'\0'); output.write(count); output.write(tracks)
        if stream.read(1):
            raise ValueError('Unexpected trailing COLMAP records')
    return mapping


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', default='/home/intern/HDR-GS/data_hdr/synthetic')
    p.add_argument('--report-dir', required=True)
    p.add_argument('--scan-only', action='store_true')
    args = p.parse_args()
    report = Path(args.report_dir).resolve(); report.mkdir(parents=True, exist_ok=True)
    scan_path = report/'exposure_scan.json'
    if not scan_path.exists():
        scan_path.write_text(json.dumps(scan(args.source_root), indent=2)+'\n')
    evidence = json.loads(scan_path.read_text())
    if args.scan_only:
        return
    # One condition per distinct scene; enough anchors and paired EXRs remain.
    selected = []
    for candidate in evidence['scenes']:
        if (candidate['train_scale_anchor_fraction'] >= .2 and candidate['exr_files'] >= 35
                and candidate['scene'] not in {v['scene'] for v in selected}):
            selected.append(candidate)
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError('Need two suitable larger-overexposure scenes')
    manifest = []
    for candidate in selected:
        source = Path(candidate['source'])
        name = f"{candidate['scene']}_exp{candidate['exposure_index']}"
        dest = report/'scenes'/name
        if dest.exists():
            raise FileExistsError(dest)
        mapping = rebind(source/'sparse/0', dest/'sparse/0', candidate['exposure_index'])
        (dest/'images').mkdir()
        for image in mapping.values():
            (dest/'images'/image).symlink_to(source/'images'/image)
        (dest/'exr').symlink_to(source/'exr', target_is_directory=True)
        original = SceneDataset(source, 256, '*', seed=0, initial_points=5000)
        bound = SceneDataset(dest, 256, '*', seed=0, initial_points=5000)
        for split in ('train', 'test'):
            for a, b in zip(getattr(original, split), getattr(bound, split)):
                if mapping[a.camera.name] != b.camera.name:
                    raise AssertionError('Train/test view membership changed')
                torch.testing.assert_close(a.camera.world_to_camera, b.camera.world_to_camera, rtol=0, atol=0)
                torch.testing.assert_close(a.camera.intrinsics, b.camera.intrinsics, rtol=0, atol=0)
        torch.testing.assert_close(original.points, bound.points, rtol=0, atol=0)
        manifest.append(dict(name=name, source=str(source), bound_source=str(dest),
            exposure_index=candidate['exposure_index'], image_glob=f"*_{candidate['exposure_index']}.png",
            selection=candidate, camera_name_mapping=mapping,
            source_metadata_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source/'sparse/0').glob('*.bin')},
            image_sha256={n: hashlib.sha256((source/'images'/n).read_bytes()).hexdigest() for n in mapping.values()},
            camera_matrices_points_and_split_identical=True))
    (report/'selected_scenes.json').write_text(json.dumps(manifest, indent=2)+'\n')
    canvas = Image.new('RGB', (4*256, 2*560), 'white'); draw = ImageDraw.Draw(canvas)
    for i, entry in enumerate(manifest):
        scene = SceneDataset(entry['bound_source'], 256, '*', seed=0)
        candidates = sorted([v for v in entry['selection']['per_view'] if v['split'] == 'train'],
                            key=lambda v: v['pixel_any_fraction'], reverse=True)[:4]
        for j, view in enumerate(candidates):
            obs = next(v for v in scene.train if v.camera.name == view['view'])
            ldr = scene.target(obs, 'cpu')[0]
            rgb = linear_to_srgb(ldr).clamp(0, 1).permute(1, 2, 0).numpy()
            mask = (ldr >= .985).any(0).numpy()
            overlay = rgb.copy(); overlay[mask] = .4*overlay[mask]+.6*np.array([1., 0., 0.])
            y = i*560
            draw.text((j*256+5, y+5), f"{entry['name']} {view['view']}: {100*view['pixel_any_fraction']:.1f}%", fill='black')
            canvas.paste(Image.fromarray((rgb*255).round().astype('uint8')), (j*256, y+24))
            canvas.paste(Image.fromarray((overlay*255).round().astype('uint8')), (j*256, y+290))
    canvas.save(report/'selected_overexposure_examples.png')
    print(json.dumps([{k: e[k] for k in ('name', 'bound_source', 'image_glob')} for e in manifest], indent=2))


if __name__ == '__main__':
    main()
