"""Wait for the locked market-summary history scores and replay them."""
import json
import argparse
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import fuse_epochs, fuse_seeds

BATCH=ROOT/'outputs/weekly_followup_v1'
WINDOWS={42:[2,3,4],43:[1,2,3],44:[5,6,7]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--decision',type=Path,default=BATCH/'registry/market_history_decision.json')
    decision=parser.parse_args().decision
    while not decision.exists():
        state=BATCH/'queue/state/CS_market_s44_a1.json'
        if state.exists() and json.loads(state.read_text()).get('state') in ('failed','BLOCKED'):
            print('market seed44 failed; history unavailable',flush=True)
            return
        cpu=BATCH/'registry/CS_market_s44_a1_cpu_status.json'
        if cpu.exists() and 'failed' in json.loads(cpu.read_text())['result'].lower():
            print('market CPU analysis failed; history unavailable',flush=True)
            return
        time.sleep(15)
    if not json.loads(decision.read_text())['eligible']:
        print('market ensemble did not pass validation',flush=True)
        return
    for seed in WINDOWS:
        state=BATCH/f'queue/state/CS_market_s{seed}_history_v2.json'
        while not state.exists() or json.loads(state.read_text()).get('state') not in ('done','failed','BLOCKED'):
            time.sleep(15)
        if json.loads(state.read_text())['state']!='done':
            print(f'market history seed {seed} failed',flush=True)
            return
    cache=BATCH/'cache/market_history_3seed'
    cache.mkdir(parents=True,exist_ok=True)
    for arm in ('market','B0','CS'):
        frames=[]
        for seed,window in WINDOWS.items():
            path=(BATCH/f'eval/CS_market_s{seed}_history_v2/history_scores.parquet' if arm=='market'
                  else ROOT/f'outputs/weekly_architecture_v1/eval/history_{arm}_s{seed}/history_scores.parquet')
            frame=pd.read_parquet(path)
            frame['date']=pd.to_datetime(frame.date)
            frames.append(fuse_epochs(frame,window))
        frame=fuse_seeds(frames)
        folder=cache/arm
        folder.mkdir(exist_ok=True)
        output=folder/'history_scores.parquet'
        expected=pd.concat([frame.assign(epoch=e) for e in (2,3,4)],ignore_index=True)
        if output.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(output),expected)
        else:
            expected.to_parquet(output,index=False)
    data=ROOT/'data/sw_580_observed_features_2000_fri_path30'
    for parent in ('B0','CS'):
        output=BATCH/f'eval/CS_market_3seed_history_vs_{parent}_v2'
        if (output/'metrics.json').is_file() and (output/'weekly.parquet').is_file():
            continue
        cmd=[sys.executable,'-u','scripts/followup_compare.py','--phase','history',
             '--candidate',str(cache/'market'),'--control',str(cache/parent),
             '--b0',str(cache/'B0'),'--data',str(data),
             '--sessions',str(BATCH/'cache/open_sessions.parquet'),'--out',str(output)]
        subprocess.run(cmd,cwd=ROOT,check=True)
    print('market historical comparisons completed',flush=True)


if __name__=='__main__':
    main()
