"""Run matched short Phase-2 ablations sequentially; commands and results are saved."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='/home/intern/HDR-GS/data_hdr/synthetic/dog')
    p.add_argument('--pseudo-dir',default='outputs/phase2/pseudo')
    p.add_argument('--output',default='outputs/phase2/ablations')
    p.add_argument('--iterations',type=int,default=1000)
    p.add_argument('--max-dimension',type=int,default=256)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--only',nargs='*',help='Optional names from the variant list')
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    baseline={'latent':16,'decoder':'cnn','stage':200,'pseudo':.1,'lpips':.01,'cross':.05}
    variants={'cnn16_two_stage':{},'cnn0_two_stage':{'latent':0},'cnn32_two_stage':{'latent':32},
              'vae16_two_stage':{'decoder':'vae'},'unet16_two_stage':{'decoder':'unet'},
              'cnn16_joint':{'stage':0},'cnn16_no_prior':{'pseudo':0.,'lpips':0.,'cross':0.},
              'cnn16_no_cross':{'cross':0.}}
    env=os.environ.copy();env['OMP_NUM_THREADS']='2'
    results=[]
    for name, changes in variants.items():
        if args.only is not None and name not in args.only:
            continue
        settings={**baseline,**changes}
        stage=min(settings['stage'],max(args.iterations-1,0))
        d=out/name;d.mkdir(parents=True,exist_ok=True)
        train=[sys.executable,'train.py','--source',args.source,'--output',str(d),'--image-glob','*_3.png',
               '--max-dimension',str(args.max_dimension),'--initial-points','5000','--max-points','16000',
               '--iterations',str(args.iterations),'--stage1-steps',str(stage),'--latent-dim',str(settings['latent']),
               '--decoder',settings['decoder'],'--pseudo-dir',args.pseudo_dir,'--pseudo-weight',str(settings['pseudo']),
               '--lpips-weight',str(settings['lpips']),'--cross-view-weight',str(settings['cross']),
               '--seed',str(args.seed),
               '--densify-from','100','--densify-until','700','--densify-interval','100',
               '--save-every',str(args.iterations),'--log-every','50']
        (d/'command.json').write_text(json.dumps(train,indent=2)+'\n')
        print(f'START {name}',flush=True);started=time.monotonic()
        with (d/'stdout.log').open('w') as f:
            result=subprocess.run(train,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            print(f'FAILED {name}: {result.returncode}',flush=True)
            results.append({'name':name,'error':f'training exit {result.returncode}'});continue
        ck=d/f'checkpoint_{args.iterations:06d}.pt'
        evaluate=[sys.executable,'scripts/evaluate_hdr.py','--checkpoint',str(ck),'--output',str(d/'hdr_metrics.json')]
        with (d/'evaluation.log').open('w') as f:
            result=subprocess.run(evaluate,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            print(f'FAILED evaluation {name}: {result.returncode}',flush=True)
            results.append({'name':name,'error':f'evaluation exit {result.returncode}'});continue
        metrics=json.loads((d/'hdr_metrics.json').read_text())
        records=[json.loads(x) for x in (d/'train_metrics.jsonl').read_text().splitlines()]
        item={'name':name,'settings':settings,'training_loop_seconds':records[-1]['elapsed_seconds'],
              'total_train_and_eval_seconds':round(time.monotonic()-started,2),
              'peak_memory_gib':max(x['peak_memory_gib'] for x in records),
              **{k:v for k,v in metrics.items() if k.startswith('mean_')}}
        results.append(item)
        (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        print('DONE '+json.dumps(item),flush=True)
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    if any('error' in r for r in results): sys.exit(1)

if __name__=='__main__':main()
