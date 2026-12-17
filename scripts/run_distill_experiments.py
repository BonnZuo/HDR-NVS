"""Run the four documented 7k cases, then re-evaluate immutable old baselines."""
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
REPORT = ROOT/'outputs/distill_report'
CASES = [('distill_A_cnn_7k', 'cnn', 'final_only', 0),
         ('distill_C_final_only_7k', 'recurrent_logev', 'final_only', 0),
         ('distill_C_stepwise_7k', 'recurrent_logev', 'stepwise', 0),
         ('distill_C_full_7k', 'recurrent_logev', 'stepwise', 2000)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    if '\nOK\n' not in (REPORT/'unit_tests.log').read_text():
        raise RuntimeError('Full test suite must pass first')
    for name, *_ in CASES:
        if (ROOT/'outputs'/name).exists():
            raise FileExistsError(name)
    prior = ROOT/'outputs/priors/dog_recurrenthdr_k3'
    pm = json.loads((prior/'manifest.json').read_text())
    if any(v['executions'] != 3 for v in pm['views'].values()):
        raise ValueError('Teachers must execute all three stages')
    before = {str(p.relative_to(ROOT)): sha(p) for directory in (ROOT/'outputs').glob('pilot_*')
              for p in directory.rglob('*') if p.is_file()}
    (REPORT/'original_artifact_hashes.json').write_text(json.dumps(before, indent=2)+'\n')
    files = [ROOT/'train.py', ROOT/'render.py', ROOT/'recurrenthdr_hdr.md']
    files += sorted((ROOT/'hdr_nvs').glob('*.py'))+sorted((ROOT/'tests').glob('*.py'))
    files += [Path(__file__), ROOT/'scripts/prepare_recurrent_hdr_priors.py', ROOT/'scripts/summarize_distill.py']
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
                    omp_num_threads=2, runs=[], source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                    teacher_python='/home/intern/RecurrentHDR/.venv/bin/python',
                    prior_manifest_sha256=sha(prior/'manifest.json'),
                    gpu=subprocess.check_output(['nvidia-smi'], text=True),
                    shared_warmup_steps=500, note='All four cases use documented warmup=500, including CNN')
    with tarfile.open(REPORT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    commands = []
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    def record():
        (REPORT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    def run(command, log):
        commands.append('OMP_NUM_THREADS=2 '+shlex.join(command))
        (REPORT/'commands.sh').write_text('# Run from /home/intern/HDR-NVS_Idea1\n'+'\n'.join(commands)+'\n')
        print('RUN '+shlex.join(command), flush=True)
        with (REPORT/log).open('w') as stream:
            subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('DONE '+log, flush=True)
    record()
    for name, architecture, mode, consensus in CASES:
        output = ROOT/'outputs'/name
        command = [sys.executable, 'train.py', '--source', '/home/intern/HDR-GS/data_hdr/synthetic/dog',
            '--output', str(output), '--image-glob', '*_3.png', '--seed', '0', '--decoder-type', architecture,
            '--recurrent-steps', '3', '--max-step-ev', '2.0', '--soft-mask-threshold', '.90',
            '--soft-mask-sharpness', '40.0', '--decoder-warmup-steps', '500', '--prior-dir', str(prior),
            '--prior-mode', mode, '--distill-weight', '.1', '--step-weights', '.2,.3,.5',
            '--consensus-start-step', str(consensus), '--consensus-gamma', '1.5', '--latent-dim', '16',
            '--decoder-hidden', '32', '--alpha', '.05', '--max-dimension', '256', '--initial-points', '5000',
            '--max-points', '50000', '--iterations', '7000', '--densify-from', '200', '--densify-until', '4000',
            '--densify-interval', '100', '--save-every', '3500', '--log-every', '50']
        run(command, name+'_train.log')
        run([sys.executable, 'render.py', '--checkpoint', str(output/'checkpoint_007000.pt'),
             '--gt-hdr-dir', '/home/intern/HDR-GS/data_hdr/synthetic/dog/exr',
             '--output', str(output/'test_renders'), '--components'], name+'_render.log')
        manifest['runs'].append(dict(name=name, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        record()
    for name in ('pilot_C_fix_7k', 'pilot_A_cnn_7k'):
        run([sys.executable, 'render.py', '--checkpoint', str(ROOT/'outputs'/name/'checkpoint_007000.pt'),
             '--gt-hdr-dir', '/home/intern/HDR-GS/data_hdr/synthetic/dog/exr',
             '--output', str(REPORT/(name+'_hdr_eval'))], name+'_hdr_eval.log')
    changed = [p for p, old in before.items() if not (ROOT/p).is_file() or sha(ROOT/p) != old]
    if changed:
        raise AssertionError(f'Old artifacts changed: {changed}')
    manifest['original_artifacts_unchanged'] = True
    manifest['finished'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    record()
    run([sys.executable, 'scripts/summarize_distill.py'], 'summary.log')


if __name__ == '__main__':
    main()
