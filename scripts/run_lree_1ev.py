"""Six sequential, from-scratch 10k LREE controls using existing train-only caches."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/lree_1ev_report'
OLD = ROOT/'outputs/overexposure_report_20261125'
GROUPS = ('convgru_baseline', 'lree_1ev_native', 'lree_1ev_prog')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    selected = {s['name']: s for s in json.loads((OLD/'selected_scenes.json').read_text())}
    targets = [ROOT/'outputs/lree_1ev_10k'/s/g for s in ('chair_exp4', 'bear_exp4') for g in GROUPS]
    if any(p.exists() for p in targets):
        raise FileExistsError('Refusing to overwrite any LREE experiment directory')
    test_log = (OUT/'unit_tests.log').read_text()
    count = int(re.search(r'Ran (\d+) tests', test_log)[1])
    if count < 54 or '\nOK\n' not in test_log:
        raise RuntimeError('Full test suite has not passed')
    source = [ROOT/'train.py', ROOT/'render.py', *sorted((ROOT/'hdr_nvs').glob('*.py')),
              *sorted((ROOT/'tests').glob('*.py')), Path(__file__), ROOT/'scripts/summarize_lree_1ev.py']
    if not all(p.is_file() for p in source):
        raise FileNotFoundError('Missing reproducibility source')
    protected = {}
    for name, scene in selected.items():
        paths = [*Path(scene['bound_source']).rglob('*'), *(OLD/'priors'/name).rglob('*'),
                 ROOT/'outputs'/f'overexp_{name}_baseline_7k/checkpoint_007000.pt',
                 *(ROOT/'outputs'/f'overexp_{name}_baseline_7k/test_renders').glob('*')]
        protected.update({str(p.relative_to(ROOT)): digest(p) for p in paths if p.is_file()})
    (OUT/'reused_artifact_hashes.json').write_text(json.dumps(protected, indent=2)+'\n')
    manifest = dict(started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        python=sys.executable, omp_num_threads=2, unit_tests=count, status='running',
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source}, runs=[])
    with tarfile.open(OUT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for p in source:
            archive.add(p, arcname=str(p.relative_to(ROOT)))
    commands = ['# Complete tests before launching experiments:',
                'OMP_NUM_THREADS=2 '+shlex.join([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])]
    def record():
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    def run(command, name):
        commands.append('OMP_NUM_THREADS=2 '+shlex.join(command))
        (OUT/'commands.sh').write_text('# Run from '+str(ROOT)+'\n'+'\n'.join(commands)+'\n')
        print('RUN '+name, flush=True)
        with (OUT/(name+'.log')).open('w') as stream:
            subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1'),
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('DONE '+name, flush=True)
    record()
    try:
        for name in ('chair_exp4', 'bear_exp4'):
            scene = selected[name]
            baseline = ROOT/'outputs'/f'overexp_{name}_baseline_7k'
            run([sys.executable, 'render.py', '--checkpoint', str(baseline/'checkpoint_007000.pt'),
                 '--output', str(OUT/'legacy_rerender'/name), '--components', '--gt-hdr-dir',
                 str(Path(scene['bound_source'])/'exr')], name+'_legacy_render')
            for group in GROUPS:
                output = ROOT/'outputs/lree_1ev_10k'/name/group
                is_lree = group != 'convgru_baseline'
                mode = dict(convgru_baseline='final_progressive', lree_1ev_native='native_steps',
                            lree_1ev_prog='ev1_progressive')[group]
                command = [sys.executable, 'train.py', '--source', scene['bound_source'], '--output', str(output),
                    '--image-glob', scene['image_glob'], '--seed', '0', '--max-dimension', '256',
                    '--decoder-type', 'lree_1ev' if is_lree else 'recurrent_logev',
                    '--latent-dim', '16', '--decoder-hidden', '32', '--recurrent-steps', '3',
                    '--max-step-ev', '1' if is_lree else '2', '--soft-mask-mode', 'channel',
                    '--soft-mask-threshold', '.90', '--soft-mask-sharpness', '40',
                    '--initial-points', '5000', '--max-points', '50000', '--iterations', '10000',
                    '--decoder-warmup-steps', '8500', '--freeze-base-after-step', '8500',
                    '--densify-from', '200', '--densify-until', '5000', '--densify-interval', '100',
                    '--alpha', '.05', '--distill-weight', '.1', '--consensus-start-step', '0',
                    '--distill-mask-mode', 'channel', '--channel-sat-threshold', '.985',
                    '--prior-dir', str(OLD/'priors'/name), '--prior-mode', 'stepwise',
                    '--prior-target-mode', mode, '--progressive-caps', '1.5,3.0',
                    '--step-weights', '.2,.3,.5', '--save-every', '10000',
                    '--save-steps', '8500', '8501', '--log-every', '100']
                run(command, name+'_'+group+'_train')
                for step, destination in ((8500, 'stage1_renders'), (10000, 'test_renders')):
                    run([sys.executable, 'render.py', '--checkpoint', str(output/f'checkpoint_{step:06d}.pt'),
                         '--output', str(output/destination), '--components', '--gt-hdr-dir',
                         str(Path(scene['bound_source'])/'exr'), '--benchmark-repeats', '20'],
                        name+'_'+group+f'_render_{step}')
                if group == 'lree_1ev_prog':
                    run([sys.executable, 'render.py', '--checkpoint', str(output/'checkpoint_010000.pt'),
                         '--output', str(output/'infer4_renders'), '--components', '--gt-hdr-dir',
                         str(Path(scene['bound_source'])/'exr'), '--infer-steps', '4', '--benchmark-repeats', '20'],
                        name+'_'+group+'_infer4')
                manifest['runs'].append(dict(scene=name, group=group, output=str(output.relative_to(ROOT)),
                    steps=10000, prior_target_mode=mode, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
                record()
        run([sys.executable, 'scripts/summarize_lree_1ev.py'], 'summary')
        manifest.update(status='complete', finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        record()


if __name__ == '__main__':
    main()
