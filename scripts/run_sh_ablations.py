"""Run smoke tests, three 10k-step SH ablations, evaluation and trajectories sequentially."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [('A', 'sh_residual', 16, 32, .05, 'ablation_expA_sh3'),
            ('B', 'full_latent', 32, 64, 0., 'ablation_expB_full_latent'),
            ('C', 'sh0_residual', 16, 32, .05, 'ablation_expC_sh0')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='/home/intern/HDR-GS/data_hdr/synthetic/dog')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    prov = ROOT/'outputs/sh_ablation_provenance'
    prov.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '2'
    commands = []
    def run(command, log):
        commands.append({'command': command, 'log': str(log), 'started': time.time()})
        (prov/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        print('START '+str(log), flush=True)
        with Path(log).open('w') as f:
            subprocess.run([sys.executable]+command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        print('DONE '+str(log), flush=True)
    phases = ['smoke'] if args.smoke_only else ['smoke', 'main']
    for phase in phases:
        for label, mode, latent, hidden, alpha, name in VARIANTS:
            out = ROOT/'outputs'/('sh_smoke_'+label if phase == 'smoke' else name)
            out.mkdir(parents=True, exist_ok=True)
            steps, size = (300, 128) if phase == 'smoke' else (10000, 400)
            final = out/f'checkpoint_{steps:06d}.pt'
            command = ['train.py', '--source', args.source, '--output', str(out), '--image-glob', '*_3.png',
                    '--color-mode', mode, '--latent-dim', str(latent), '--decoder-hidden', str(hidden), '--alpha', str(alpha),
                    '--max-dimension', str(size), '--iterations', str(steps), '--initial-points', '10000', '--max-points', '200000',
                    '--eval-every', '8', '--seed', str(args.seed), '--densify-from', '500', '--densify-until', '7000',
                    '--densify-interval', '100', '--save-every', '2500', '--log-every', '50',
                    '--save-steps', '500', '2000', '5000', '10000']
            (out/'command.json').write_text(json.dumps([sys.executable]+command, indent=2)+'\n')
            if not final.exists():
                # Resume the most recent completed snapshot after an interrupted invocation.
                checkpoints = sorted(out.glob('checkpoint_*.pt'))
                if checkpoints:
                    command += ['--resume', str(checkpoints[-1])]
                run(command, out/'stdout.log')
            if phase == 'smoke':
                run(['scripts/evaluate_sh_ablation.py', '--checkpoint', str(final), '--output', str(out/'metrics.json')], out/'evaluation.log')
                continue
            for checkpoint in sorted(out.glob('checkpoint_*.pt')):
                step = int(checkpoint.stem.split('_')[-1])
                metric = out/f'eval_{step:06d}.json'
                if not metric.exists():
                    run(['scripts/evaluate_sh_ablation.py', '--checkpoint', str(checkpoint), '--output', str(metric)] +
                        (['--final'] if step == 10000 else []), out/f'eval_{step:06d}.log')
            for split in ['test', 'train']:
                run(['render.py', '--checkpoint', str(final), '--split', split, '--components',
                     '--output', str(out/(split+'_renders'))], out/(split+'_render.log'))
            run(['scripts/render_trajectory.py', '--checkpoint', str(final), '--size', '400', '--frames', '96',
                 '--output', str(out/'novel_renders')], out/'trajectory.log')
    sources = list((ROOT/'hdr_nvs').glob('*.py')) + [ROOT/'train.py', ROOT/'render.py'] + list((ROOT/'scripts').glob('*sh*py'))
    (prov/'source_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2)+'\n')
    print('ALL REQUESTED RUNS COMPLETED', flush=True)


if __name__ == '__main__':
    main()
