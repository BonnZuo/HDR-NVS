"""Test existing large-overexposure inputs with matched 7k controls and frozen 1k diagnostics."""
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
OUT = ROOT/'outputs/overexposure_report_20261125'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selected = json.loads((OUT/'selected_scenes.json').read_text())
    configs = [(s, mode, f"overexp_{s['name']}_{mode}_{'1k' if mode == 'freeze' else '7k'}")
               for s in selected for mode in ('baseline', 'fixed', 'freeze')]
    for _, _, name in configs:
        if (ROOT/'outputs'/name).exists():
            raise FileExistsError(name)
    verified = json.loads((ROOT/'outputs/recurrenthdr_fix_report/final_audit.json').read_text())
    checked = {p: digest(ROOT/p) == sha for p, sha in verified['final_source_sha256'].items()
               if p == 'train.py' or p == 'render.py' or p.startswith('hdr_nvs/')}
    if not all(checked.values()):
        raise RuntimeError('Core source differs from the 42-test validated version')
    protected = {str(p.relative_to(ROOT)): digest(p) for d in (ROOT/'outputs').iterdir()
                 if d.is_dir() and (d.name.startswith('pilot_') or d.name.startswith('distill_'))
                 for p in d.rglob('*') if p.is_file()}
    (OUT/'original_artifact_hashes.json').write_text(json.dumps(protected, indent=2)+'\n')
    source = [ROOT/'train.py', ROOT/'render.py', *sorted((ROOT/'hdr_nvs').glob('*.py')),
              ROOT/'scripts/prepare_overexposure_scenes.py', Path(__file__), ROOT/'scripts/summarize_overexposure_tests.py',
              ROOT/'scripts/prepare_recurrent_hdr_priors.py']
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), python=sys.executable,
        teacher_python='/home/intern/RecurrentHDR/.venv/bin/python', omp_num_threads=2,
        selection='Top two distinct scenes by training LDR clipped pixel coverage at linear .985, anchors>=20%',
        validated_core_unchanged=checked, validated_unit_tests=42,
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source}, runs=[])
    with tarfile.open(OUT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for p in source:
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
    for scene in selected:
        prior = OUT/'priors'/scene['name']
        run([manifest['teacher_python'], 'scripts/prepare_recurrent_hdr_priors.py', '--source', scene['bound_source'],
             '--output', str(prior), '--image-glob', scene['image_glob'], '--max-dimension', '256', '--steps', '3', '--seed', '0'],
             scene['name']+'_prepare_priors.log')
        for _, mode, name in [item for item in configs if item[0]['name'] == scene['name']]:
            frozen = mode == 'freeze'; iterations = 1000 if frozen else 7000
            command = [sys.executable, 'train.py', '--source', scene['bound_source'], '--output', str(ROOT/'outputs'/name),
                '--image-glob', scene['image_glob'], '--seed', '0', '--decoder-type', 'recurrent_logev',
                '--latent-dim', '16', '--decoder-hidden', '32', '--recurrent-steps', '3', '--max-step-ev', '2',
                '--soft-mask-threshold', '.90', '--soft-mask-sharpness', '40', '--alpha', '.05',
                '--max-dimension', '256', '--initial-points', '5000', '--max-points', '50000',
                '--iterations', str(iterations), '--decoder-warmup-steps', '0' if frozen else '500',
                '--densify-from', '200', '--densify-until', '4000', '--densify-interval', '100',
                '--save-every', '500' if frozen else '3500', '--log-every', '100']
            if mode != 'baseline':
                command += ['--prior-dir', str(prior), '--prior-mode', 'stepwise', '--distill-weight', '.1',
                    '--step-weights', '.2,.3,.5', '--consensus-start-step', '0', '--distill-mask-mode', 'channel',
                    '--channel-sat-threshold', '.985', '--prior-target-mode', 'final_progressive', '--progressive-caps', '1.5,3.0']
            if mode == 'fixed':
                command += ['--base-upper-weight', '.1', '--detach-base-in-distill']
            elif frozen:
                command += ['--freeze-base-gs', '--init-checkpoint',
                    str(ROOT/'outputs'/f"overexp_{scene['name']}_baseline_7k"/'checkpoint_007000.pt')]
            run(command, name+'_train.log')
            run([sys.executable, 'render.py', '--checkpoint', str(ROOT/'outputs'/name/f'checkpoint_{iterations:06d}.pt'),
                '--output', str(ROOT/'outputs'/name/'test_renders'), '--components', '--gt-hdr-dir',
                str(Path(scene['bound_source'])/'exr')], name+'_render.log')
            manifest['runs'].append(dict(scene=scene['name'], mode=mode, output=name, steps=iterations,
                finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
            record()
    if any(not (ROOT/p).is_file() or digest(ROOT/p) != old for p, old in protected.items()):
        raise AssertionError('Original experiment artifacts changed')
    manifest['original_artifacts_unchanged'] = True
    manifest['original_files_verified'] = len(protected)
    manifest['finished'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    record()
    run([sys.executable, 'scripts/summarize_overexposure_tests.py'], 'summary.log')


if __name__ == '__main__':
    main()
