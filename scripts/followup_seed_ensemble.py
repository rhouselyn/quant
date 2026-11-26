"""Replay matched seed-42/43 score ensembles after the second seed finishes."""
from pathlib import Path
import argparse
import subprocess
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import load_scores


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['industry','market'],default='industry')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43])
    args=parser.parse_args()
    windows={42:[2,3,4],43:[1,2,3],44:[5,6,7]}
    data=ROOT/'outputs/weekly_architecture_v1/dev_data'
    batch=ROOT/'outputs/weekly_followup_v1'
    cache=batch/f'cache/{args.arm}_{len(args.seeds)}seed'
    cache.mkdir(parents=True,exist_ok=True)
    sets={
        args.arm:[batch/f'runs/CS_{args.arm}_s{seed}_a{3 if seed==42 else 1}' for seed in args.seeds],
        'CS':[ROOT/f'outputs/weekly_architecture_v1/runs/CS_s{seed}' for seed in args.seeds],
        'B0':[ROOT/f'outputs/weekly_architecture_v1/runs/B0_s{seed}' for seed in args.seeds],
    }
    for name,runs in sets.items():
        frame=load_scores(runs,[windows[seed] for seed in args.seeds],data)
        dest=cache/name
        dest.mkdir(exist_ok=True)
        expected=pd.concat([frame.assign(epoch=e) for e in (2,3,4)],ignore_index=True)
        output=dest/'dev_scores.parquet'
        if output.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(output),expected)
        else:
            expected.to_parquet(output,index=False)
    for parent in ('B0','CS'):
        output=batch/f'eval/CS_{args.arm}_{len(args.seeds)}seed_vs_{parent}_v2'
        if (output/'metrics.json').is_file() and (output/'weekly.parquet').is_file():
            continue
        cmd=[sys.executable,'-u','scripts/followup_compare.py',
             '--candidate',str(cache/args.arm),'--control',str(cache/parent),
             '--b0',str(cache/'B0'),'--data',str(data),
             '--sessions',str(batch/'cache/open_sessions.parquet'),
             '--out',str(output)]
        subprocess.run(cmd,cwd=ROOT,check=True)


if __name__=='__main__':
    main()
