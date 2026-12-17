"""Evaluate saved Stage-1 boundaries without adding training budget."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/twostage_7k_report'


def main():
    manifest = json.loads((OUT/'manifest.json').read_text())
    assert len(manifest['runs']) == 6 and 'finished' in manifest
    results = {}
    for name in ('chair_exp4', 'bear_exp4'):
        directory = OUT/'stage1_renders'/name
        command = [sys.executable, 'render.py', '--checkpoint',
                   str(ROOT/'outputs/twostage_7k'/name/'convgru_prog/checkpoint_005500.pt'),
                   '--output', str(directory), '--components', '--gt-hdr-dir',
                   str(ROOT/'outputs/overexposure_report_20261125/scenes'/name/'exr')]
        if not (directory/'metrics.json').exists():
            with (OUT/'commands.sh').open('a') as stream:
                stream.write('OMP_NUM_THREADS=2 '+shlex.join(command)+'\n')
            with (OUT/(name+'_stage1_render.log')).open('w') as stream:
                subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2'),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        boundary = json.loads((directory/'metrics.json').read_text())
        final = json.loads((ROOT/'outputs/twostage_7k'/name/'convgru_prog/test_renders/metrics.json').read_text())
        baseline = json.loads((ROOT/'outputs'/f'overexp_{name}_baseline_7k/test_renders/metrics.json').read_text())
        results[name] = dict(stage1_ldr_psnr=boundary['mean_psnr_linear'],
            stage2_ldr_psnr=final['mean_psnr_linear'],
            before_stage2_degradation_db=baseline['mean_psnr_linear']-boundary['mean_psnr_linear'],
            stage2_added_degradation_db=boundary['mean_psnr_linear']-final['mean_psnr_linear'])
    (OUT/'boundary_metrics.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
