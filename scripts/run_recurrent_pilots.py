"""Execute the convgru_log_ev.md protocol sequentially on one CUDA device."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='/home/intern/HDR-GS/data_hdr/synthetic/dog')
    args = parser.parse_args()
    report = ROOT/'outputs/recurrent_logev_report'
    names = ['pilot_recurrent_smoke', 'pilot_A_cnn', 'pilot_B_rec1_logev', 'pilot_C_rec3_logev']
    for name in names:
        if (ROOT/'outputs'/name).exists():
            raise FileExistsError(f'Refusing to overwrite outputs/{name}')
    report.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    files = [ROOT/'train.py', ROOT/'render.py', ROOT/'requirements.txt', ROOT/'convgru_log_ev.md']
    files += sorted((ROOT/'hdr_nvs').glob('*.py')) + sorted((ROOT/'tests').glob('*.py'))
    files += [Path(__file__).resolve()]
    datafiles = sorted((Path(args.source)/'images').glob('*_3.png'))
    datafiles += sorted(p for p in (Path(args.source)/'sparse').rglob('*') if p.is_file())
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
                    source=args.source, omp_num_threads=2,
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files+datafiles},
                    gpu=subprocess.check_output(['nvidia-smi'], text=True))
    (report/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with tarfile.open(report/'source_snapshot.tar.gz', 'w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    commands = []

    def run(command, log):
        commands.append(shlex.join(command))
        (report/'commands.sh').write_text('# OMP_NUM_THREADS=2; run from repository root\n'+'\n'.join(commands)+'\n')
        print(f'RUN {shlex.join(command)}', flush=True)
        with log.open('w') as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f'DONE {log}', flush=True)

    run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], report/'unit_tests.log')
    common = [sys.executable, 'train.py', '--source', args.source, '--image-glob', '*_3.png',
              '--latent-dim', '16', '--decoder-hidden', '32', '--alpha', '0.05',
              '--soft-sat-threshold', '0.85', '--seed', '0']
    configurations = [
        (names[0], ['--decoder-type', 'recurrent_logev', '--recurrent-steps', '3', '--max-step-ev', '2.0'],
         ['--max-dimension', '128', '--initial-points', '3000', '--max-points', '6000',
          '--iterations', '300', '--densify-from', '40', '--densify-until', '220',
          '--densify-interval', '20', '--save-every', '150', '--log-every', '10']),
        (names[1], ['--decoder-type', 'cnn'], []),
        (names[2], ['--decoder-type', 'recurrent_logev', '--recurrent-steps', '1', '--max-step-ev', '6.0'], []),
        (names[3], ['--decoder-type', 'recurrent_logev', '--recurrent-steps', '3', '--max-step-ev', '2.0'], []),
    ]
    pilot = ['--max-dimension', '256', '--initial-points', '5000', '--max-points', '50000',
             '--iterations', '3000', '--densify-from', '200', '--densify-until', '2000',
             '--densify-interval', '100', '--save-every', '1500', '--log-every', '50']
    for name, decoder, schedule in configurations:
        output = ROOT/'outputs'/name
        run(common+['--output', str(output)]+decoder+(schedule or pilot), report/f'{name}_train.log')
        step = 300 if schedule else 3000
        run([sys.executable, 'render.py', '--checkpoint', str(output/f'checkpoint_{step:06d}.pt'),
             '--output', str(output/'test_renders'), '--components'], report/f'{name}_render.log')
    manifest['finished'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    (report/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
