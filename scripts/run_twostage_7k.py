"""Run the six requested sequential, from-scratch 7k two-stage controls."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/twostage_7k_report'
OLD = ROOT/'outputs/overexposure_report_20261125'


def main():
    selected = {s['name']: s for s in json.loads((OLD/'selected_scenes.json').read_text())}
    groups = ('cnn_final', 'convgru_final', 'convgru_prog')
    targets = [ROOT/'outputs/twostage_7k'/s/g for s in ('chair_exp4', 'bear_exp4') for g in groups]
    if any(p.exists() for p in targets):
        raise FileExistsError('Refusing to overwrite a two-stage run')
    assert 'Ran 47 tests' in (OUT/'unit_tests.log').read_text()
    assert '\nOK\n' in (OUT/'unit_tests.log').read_text()
    source = [ROOT/'train.py', ROOT/'render.py', *sorted((ROOT/'hdr_nvs').glob('*.py')),
              *sorted((ROOT/'tests').glob('*.py')), Path(__file__)]
    manifest = dict(started=datetime.now().isoformat(), python=sys.executable, omp_num_threads=2,
        unit_tests=47, source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source}, runs=[])
    with tarfile.open(OUT/'source_snapshot.tar.gz', 'w:gz') as archive:
        for p in source:
            archive.add(p, arcname=str(p.relative_to(ROOT)))
    commands = []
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
    for name in ('chair_exp4', 'bear_exp4'):
        scene = selected[name]
        # Re-render old weights into a new directory; original files stay untouched.
        baseline = ROOT/'outputs'/f'overexp_{name}_baseline_7k'
        run([sys.executable, 'render.py', '--checkpoint', str(baseline/'checkpoint_007000.pt'),
             '--output', str(OUT/'legacy_rerender'/name), '--components', '--gt-hdr-dir',
             str(Path(scene['bound_source'])/'exr')], name+'_legacy_render')
        for group in groups:
            output = ROOT/'outputs/twostage_7k'/name/group
            recurrent = group != 'cnn_final'
            command = [sys.executable, 'train.py', '--source', scene['bound_source'], '--output', str(output),
                '--image-glob', scene['image_glob'], '--seed', '0', '--max-dimension', '256',
                '--decoder-type', 'recurrent_logev' if recurrent else 'cnn', '--latent-dim', '16', '--decoder-hidden', '32',
                '--initial-points', '5000', '--max-points', '50000', '--iterations', '7000',
                '--decoder-warmup-steps', '5500', '--freeze-base-after-step', '5500',
                '--densify-from', '200', '--densify-until', '4000', '--densify-interval', '100',
                '--alpha', '.05', '--distill-weight', '.05', '--consensus-start-step', '0',
                '--distill-mask-mode', 'channel', '--channel-sat-threshold', '.985',
                '--prior-dir', str(OLD/'priors'/name), '--prior-mode', 'stepwise' if group == 'convgru_prog' else 'final_only',
                '--prior-target-mode', 'final_progressive' if group == 'convgru_prog' else 'native_steps',
                '--progressive-caps', '1.5,3.0', '--step-weights', '.2,.3,.5',
                '--save-every', '3500', '--save-steps', '5500', '5501', '--log-every', '100']
            if recurrent:
                command += ['--recurrent-steps', '3', '--max-step-ev', '2', '--soft-mask-mode', 'channel',
                            '--soft-mask-threshold', '.95', '--soft-mask-sharpness', '40']
            run(command, name+'_'+group+'_train')
            run([sys.executable, 'render.py', '--checkpoint', str(output/'checkpoint_007000.pt'),
                 '--output', str(output/'test_renders'), '--components', '--gt-hdr-dir',
                 str(Path(scene['bound_source'])/'exr')], name+'_'+group+'_render')
            manifest['runs'].append(dict(scene=name, group=group, output=str(output.relative_to(ROOT)),
                                         steps=7000, finished=datetime.now().isoformat()))
            record()
    manifest['finished'] = datetime.now().isoformat()
    record()


if __name__ == '__main__':
    main()
