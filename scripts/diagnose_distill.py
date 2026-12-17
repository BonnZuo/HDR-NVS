"""Post-hoc LDR error decomposition; reads saved predictions, performs no training."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from hdr_nvs.data import SceneDataset, srgb_to_linear

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/distill_report'


def main():
    results = json.loads((OUT/'results.json').read_text())
    scene = SceneDataset('/home/intern/HDR-GS/data_hdr/synthetic/dog', 256, '*_3.png', seed=0)
    threshold = float(srgb_to_linear(torch.tensor(.95)))
    rows = []
    for experiment in results['experiments']:
        name = experiment['experiment']
        directory = OUT/(name+'_hdr_eval') if name.startswith('pilot') else ROOT/'outputs'/name/'test_renders'
        regions = {key: dict(squared_error=0., count=0, pred_clipped_low_gt=0)
                   for key in ('unsaturated', 'near_saturated', 'fully_clipped')}
        for view in scene.test:
            stem = Path(view.camera.name).stem
            hdr = torch.from_numpy(np.load(next(directory.glob(f'*_{stem}_hdr.npy')))).permute(2, 0, 1)[None]
            target = scene.target(view, 'cpu')
            error = (hdr.clamp(0, 1)-target).square()
            maximum = target.amax(1, keepdim=True)
            masks = dict(unsaturated=maximum <= threshold,
                         near_saturated=(maximum > threshold) & (maximum < .999),
                         fully_clipped=maximum >= .999)
            for key, mask in masks.items():
                mask = mask.expand_as(error)
                regions[key]['squared_error'] += float(error[mask].sum())
                regions[key]['count'] += int(mask.sum())
                regions[key]['pred_clipped_low_gt'] += int(((hdr >= 1) & (target < .999) & mask).sum())
        total_error = sum(v['squared_error'] for v in regions.values())
        for values in regions.values():
            values['mse'] = values['squared_error']/max(values['count'], 1)
            values['fraction_of_total_squared_error'] = values['squared_error']/max(total_error, 1e-12)
            values['pred_clipped_but_target_below_one_fraction'] = values.pop('pred_clipped_low_gt')/max(values['count'], 1)
        rows.append(dict(experiment=name, regions=regions))
    output = dict(saturation_threshold_linear=threshold, fully_clipped_threshold=.999,
                  protocol='Per-pixel regions by maximum LDR channel; MSE pools all held-out RGB values.',
                  results=rows)
    (OUT/'ldr_error_regions.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
