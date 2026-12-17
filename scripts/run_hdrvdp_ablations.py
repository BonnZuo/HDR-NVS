"""Evaluate completed ablation checkpoints with the same HDR-VDP display settings."""
import argparse,json,os,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/phase2/ablations');p.add_argument('--size',type=int,default=256);p.add_argument('--step',type=int,default=1000);args=p.parse_args()
    root=Path(args.root).resolve();run=json.loads((root/'summary.json').read_text());env=os.environ.copy();env['OMP_NUM_THREADS']='2'
    for row in run:
        if 'error' in row:continue
        name=row['name'];d=root/name;print('HDRVDP START',name,flush=True)
        cmd=[sys.executable,'scripts/evaluate_hdrvdp3.py','--checkpoint',str(d/f'checkpoint_{args.step:06d}.pt'),'--output',str(d/'hdrvdp3'),'--size',str(args.size)]
        result=subprocess.run(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
        if result.returncode:
            row['hdrvdp_error']=result.returncode;print('HDRVDP FAILED',name,flush=True)
        else:
            score=json.loads((d/'hdrvdp3/metrics.json').read_text())['mean_q_jod']
            row['mean_hdrvdp3_q_jod']=score;print('HDRVDP DONE',name,score,flush=True)
        (root/'summary_hdrvdp.json').write_text(json.dumps(run,indent=2)+'\n')
    if any('hdrvdp_error' in row for row in run):sys.exit(1)

if __name__=='__main__':main()
