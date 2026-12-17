"""Run the requested mask/warmup fixes and the matching 7k CNN control."""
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
OUT = ROOT/'outputs/recurrent_fix_report'
CASES = [('pilot_C_fix_3k', 3000, 2000, 'recurrent_logev'),
         ('pilot_C_fix_7k', 7000, 4000, 'recurrent_logev'),
         ('pilot_A_cnn_7k', 7000, 4000, 'cnn')]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    for name, *_ in CASES:
        if (ROOT/'outputs'/name).exists():
            raise FileExistsError(f'Refusing to overwrite outputs/{name}')
    test_log = (OUT/'unit_tests.log').read_text()
    if not test_log.rstrip().endswith('OK') and '\nOK\n' not in test_log:
        raise RuntimeError('Run the full unittest suite successfully first')
    before = {str(p.relative_to(ROOT)): digest(p) for directory in (ROOT/'outputs').glob('pilot_*')
              for p in directory.rglob('*') if p.is_file()}
    (OUT/'original_artifact_hashes.json').write_text(json.dumps(before, indent=2)+'\n')
    files = [ROOT/'train.py', ROOT/'render.py', Path(__file__).resolve()]
    files += sorted((ROOT/'hdr_nvs').glob('*.py'))+sorted((ROOT/'tests').glob('*.py'))
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
                    omp_num_threads=2, source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
                    gpu=subprocess.check_output(['nvidia-smi'], text=True), runs=[])
    with tarfile.open(OUT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    commands = []
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')

    def run(command, log):
        commands.append('OMP_NUM_THREADS=2 '+shlex.join(command))
        (OUT/'commands.sh').write_text('# Run from /home/intern/HDR-NVS_Idea1\n'+'\n'.join(commands)+'\n')
        print('RUN '+shlex.join(command), flush=True)
        with log.open('w') as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('DONE '+str(log), flush=True)

    for name, iterations, densify_until, decoder in CASES:
        output = ROOT/'outputs'/name
        command = [sys.executable, 'train.py', '--source', '/home/intern/HDR-GS/data_hdr/synthetic/dog',
                   '--output', str(output), '--image-glob', '*_3.png', '--decoder-type', decoder,
                   '--latent-dim', '16', '--decoder-hidden', '32', '--alpha', '.05',
                   '--recurrent-steps', '3', '--max-step-ev', '2.0', '--seed', '0',
                   '--max-dimension', '256', '--initial-points', '5000', '--max-points', '50000',
                   '--iterations', str(iterations), '--densify-from', '200', '--densify-until', str(densify_until),
                   '--densify-interval', '100', '--save-every', str(iterations//2), '--log-every', '50']
        if decoder == 'recurrent_logev':
            command += ['--soft-mask-threshold', '.90', '--soft-mask-sharpness', '40.0',
                        '--decoder-warmup-steps', '500', '--save-steps', '500']
        run(command, OUT/f'{name}_train.log')
        run([sys.executable, 'render.py', '--checkpoint', str(output/f'checkpoint_{iterations:06d}.pt'),
             '--output', str(output/'test_renders'), '--components'], OUT/f'{name}_render.log')
        manifest['runs'].append(dict(name=name, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    changed = [p for p, old_hash in before.items() if not (ROOT/p).is_file() or digest(ROOT/p) != old_hash]
    if changed:
        raise AssertionError(f'Original artifacts changed: {changed}')
    manifest['original_artifacts_unchanged'] = True
    manifest['finished'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
