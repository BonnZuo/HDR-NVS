"""Create a synchronized comparison video and frame sheet from identical camera paths."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_sh_ablations import VARIANTS
ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'outputs/sh_ablation_report'
    out.mkdir(parents=True, exist_ok=True)
    paths = [ROOT/'outputs'/v[-1]/'novel_renders' for v in VARIANTS]
    cameras = [json.loads((p/'novel_cameras.json').read_text()) for p in paths]
    assert cameras[0] == cameras[1] == cameras[2], 'Trajectory camera paths differ'
    common = ROOT/'outputs/validation/novel_cameras_sh_ablation.json'
    common.write_text(json.dumps(cameras[0], indent=2)+'\n')
    captures = [cv2.VideoCapture(str(p/'trajectory.mp4')) for p in paths]
    assert all(cap.isOpened() for cap in captures)
    w = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out/'trajectory_comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 24, (3*w, h+36))
    assert writer.isOpened()
    indices = [0, 24, 48, 72, 95]
    sheet = Image.new('RGB', (w*3, (h+36)*len(indices)), 'white')
    for i in range(96):
        frames = [cap.read() for cap in captures]
        assert all(ok for ok, _ in frames), (i, [ok for ok, _ in frames])
        canvas = np.full((h+36, w*3, 3), 255, np.uint8)
        for j, ((_, frame), variant) in enumerate(zip(frames, VARIANTS)):
            canvas[36:, j*w:(j+1)*w] = frame
            cv2.putText(canvas, f'{variant[0]}: {variant[1]} | {i:02d}', (j*w+8, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1, cv2.LINE_AA)
        writer.write(canvas)
        if i in indices:
            sheet.paste(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)), (0, indices.index(i)*(h+36)))
    writer.release()
    for cap in captures:
        cap.release()
    sheet.save(out/'trajectory_keyframes.png')
    print('PASS: 96 identical path cameras, synchronized 3-column video and keyframe sheet exported')


if __name__ == '__main__':
    main()
