"""Run the two requested 1k diagnostics without overwriting existing artifacts."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/recurrenthdr_fix_report'
CASES = ['distill_fix_diag_freeze_1k', 'distill_fix_diag_e2e_1k']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if '\nOK\n' not in (OUT/'unit_tests.log').read_text():
        raise RuntimeError('Full unittest suite must pass first')
    for name in CASES:
        if (ROOT/'outputs'/name).exists():
            raise FileExistsError(f'Refusing to overwrite {name}')
    source_files = [ROOT/'train.py', ROOT/'render.py']+sorted((ROOT/'hdr_nvs').glob('*.py'))
    source_files += sorted((ROOT/'tests').glob('*.py'))+[Path(__file__), ROOT/'scripts/summarize_distill_fixes.py']
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
        omp_num_threads=2, source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source_files}, runs=[])
    with tarfile.open(OUT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for p in source_files:
            archive.add(p, arcname=str(p.relative_to(ROOT)))
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    commands = []
    def record():
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    def run(command, log):
        commands.append('OMP_NUM_THREADS=2 '+shlex.join(command))
        (OUT/'commands.sh').write_text('# Run from /home/intern/HDR-NVS_Idea1\n'+'\n'.join(commands)+'\n')
        print('RUN '+shlex.join(command), flush=True)
        with (OUT/log).open('w') as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('DONE '+log, flush=True)
    record()
    for name in CASES:
        command = [sys.executable, 'train.py', '--source', '/home/intern/HDR-GS/data_hdr/synthetic/dog',
            '--output', str(ROOT/'outputs'/name), '--image-glob', '*_3.png', '--seed', '0',
            '--decoder-type', 'recurrent_logev', '--latent-dim', '16', '--decoder-hidden', '32',
            '--recurrent-steps', '3', '--max-step-ev', '2', '--soft-mask-threshold', '.90',
            '--soft-mask-sharpness', '40', '--alpha', '.05', '--distill-weight', '.1',
            '--prior-dir', str(ROOT/'outputs/priors/dog_recurrenthdr_k3'), '--prior-mode', 'stepwise',
            '--step-weights', '.2,.3,.5', '--consensus-start-step', '0', '--distill-mask-mode', 'channel',
            '--channel-sat-threshold', '.985', '--prior-target-mode', 'final_progressive',
            '--progressive-caps', '1.5,3.0', '--max-dimension', '256', '--initial-points', '5000',
            '--max-points', '50000', '--iterations', '1000', '--densify-interval', '100',
            '--save-every', '500', '--log-every', '50']
        if name == CASES[0]:
            command += ['--init-checkpoint', str(ROOT/'outputs/pilot_C_fix_7k/checkpoint_007000.pt'),
                        '--freeze-base-gs', '--decoder-warmup-steps', '0', '--densify-from', '200', '--densify-until', '4000']
        else:
            command += ['--base-upper-weight', '.1', '--detach-base-in-distill',
                        '--decoder-warmup-steps', '200', '--densify-from', '100', '--densify-until', '600']
        run(command, name+'_train.log')
        run([sys.executable, 'render.py', '--checkpoint', str(ROOT/'outputs'/name/'checkpoint_001000.pt'),
             '--output', str(ROOT/'outputs'/name/'test_renders'), '--components',
             '--gt-hdr-dir', '/home/intern/HDR-GS/data_hdr/synthetic/dog/exr'], name+'_render.log')
        manifest['runs'].append(dict(name=name, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        record()
    run([sys.executable, 'render.py', '--checkpoint', str(ROOT/'outputs/pilot_C_fix_7k/checkpoint_007000.pt'),
         '--output', str(OUT/'baseline_current_renders'), '--components',
         '--gt-hdr-dir', '/home/intern/HDR-GS/data_hdr/synthetic/dog/exr'], 'baseline_render.log')
    original = json.loads((OUT/'original_artifact_hashes.json').read_text())
    changed = [p for p, old in original.items() if not (ROOT/p).is_file() or digest(ROOT/p) != old]
    if changed:
        raise AssertionError(f'Original artifacts changed: {changed}')
    manifest['original_artifacts_unchanged'] = True
    manifest['original_files_verified'] = len(original)
    manifest['finished'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    record()
    run([sys.executable, 'scripts/summarize_distill_fixes.py'], 'summary.log')


if __name__ == '__main__':
    main()
