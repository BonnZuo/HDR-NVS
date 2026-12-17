"""Export aligned HDR comparisons using the exact saved evaluation scales."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from hdr_nvs.data import SceneDataset
from hdr_nvs.metrics import load_hdr_reference

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/overexposure_report_20261125'


def main():
    selected = json.loads((OUT/'selected_scenes.json').read_text())
    canvas = Image.new('RGB', (5*256, len(selected)*290), 'white')
    draw = ImageDraw.Draw(canvas)
    provenance = []
    for i, selection in enumerate(selected):
        scene = SceneDataset(selection['bound_source'], 256, selection['image_glob'], seed=0)
        records = [v for v in selection['selection']['per_view'] if v['split'] == 'test']
        view = max(records, key=lambda v: v['pixel_any_fraction'])
        obs = next(v for v in scene.test if v.camera.name == view['view'])
        stem = Path(obs.camera.name).stem
        baseline = ROOT/'outputs'/f"overexp_{selection['name']}_baseline_7k/test_renders"
        bm = json.loads((baseline/'metrics.json').read_text())
        br = next(r for r in bm['per_view'] if r['view'] == view['view'])
        reference = load_hdr_reference(Path(selection['bound_source'])/'exr', obs.camera.name,
                                       (obs.camera.height, obs.camera.width), 'cpu')[0].permute(1, 2, 0).numpy()
        peak = br['hdr_gt_p99']
        def tone(array):
            return Image.fromarray((np.log1p(5000*np.clip(array/peak, 0, 1))/np.log1p(5000)*255).round().astype('uint8'))
        images = [Image.open(next(baseline.glob(f'*_{stem}_target.png'))).convert('RGB'), tone(reference)]
        titles = [selection['name']+' '+view['view']+' LDR', 'GT mu-law, P99 shared']
        for mode, suffix in [('baseline', '7k'), ('fixed', '7k'), ('freeze', '1k')]:
            directory = ROOT/'outputs'/f"overexp_{selection['name']}_{mode}_{suffix}/test_renders"
            metrics = json.loads((directory/'metrics.json').read_text())
            row = next(r for r in metrics['per_view'] if r['view'] == view['view'])
            assert row['hdr_gt_p99'] == peak
            hdr = np.load(next(directory.glob(f'*_{stem}_hdr.npy')))*row['hdr_alignment_scale']
            images.append(tone(hdr))
            titles.append(f"{mode} mu PSNR {row['hdr_mu_psnr']:.3f}")
        for j, (image, title) in enumerate(zip(images, titles)):
            draw.text((j*256+5, i*290+5), title, fill='black')
            canvas.paste(image.resize((256, 256)), (j*256, i*290+27))
        provenance.append(dict(scene=selection['name'], view=view['view'], clipped_pixel_fraction=view['pixel_any_fraction'],
            selection='Maximum clipped fraction among five held-out LDRs; all quantitative results use all five views',
            peak_gt_p99=peak))
    canvas.save(OUT/'heldout_hdr_comparison.png')
    (OUT/'visualization_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    main()
