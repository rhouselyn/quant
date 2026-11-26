"""Evaluate frozen time-forward ranker on the already-read history window."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import build_proxy_panel, evaluation_dates, replay, replay_dates
from followup_r50 import Ranker
from r1111_common import paired_stats, perf_summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--embeddings',type=Path,required=True)
    parser.add_argument('--ranker',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--sessions',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cap',type=int)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    frame=pd.read_parquet(args.embeddings)
    frame['date']=pd.to_datetime(frame.date)
    frame=frame.sort_values(['date','score','symbol'],ascending=[True,False,True])
    frame['base_z']=frame.groupby('date').score.transform(lambda x:(x-x.mean())/(x.std(ddof=0)+1e-12))
    chosen=frame.groupby('date',sort=False).head(100).copy()
    scaler=np.load(args.ranker/'final_scaler.npz')
    features=np.stack(chosen.embedding).astype(np.float32)
    features=(features-scaler['mean'])/scaler['std']
    features=np.column_stack((features,chosen.base_z.to_numpy(dtype=np.float32)))
    panel=pd.read_parquet(args.data/'weekly.parquet')
    panel['date']=pd.to_datetime(panel.date)
    proxy=build_proxy_panel(panel,session_data=pd.read_parquet(args.sessions))
    proxy['short_ok']=False
    parent=frame[['date','symbol','score']].rename(columns={'score':'score_long'})
    parent['score_short']=parent.score_long
    base=proxy.merge(parent,on=['date','symbol'],how='left',validate='one_to_one')
    dates=replay_dates(evaluation_dates(args.data))
    dates=dates[dates>=pd.Timestamp('2021-01-08')]
    reports,weekly={},[]
    for name,mlp in [('linear',False),('mlp',True)]:
        model=Ranker(mlp)
        model.load_state_dict(torch.load(args.ranker/f'{name}_final.pt',map_location='cpu',weights_only=True),strict=True)
        with torch.no_grad():
            chosen['new_score']=model(torch.from_numpy(features)).numpy()
        merged=base.merge(chosen[['date','symbol','new_score']],on=['date','symbol'],how='left',validate='one_to_one')
        if args.cap is None:
            rank=merged.groupby('date').new_score.rank(method='first',pct=True)
            merged['score_long']=np.where(merged.new_score.notna(),rank,0.)
        else:
            selected=[]
            for day in dates:
                a=frame[frame.date.eq(day)].sort_values(['score','symbol'],ascending=[False,True])
                b=chosen[chosen.date.eq(day)].sort_values(['new_score','symbol'],ascending=[False,True])
                original=a.head(50).symbol.tolist()
                proposed=set(b.head(50).symbol)
                new=[s for s in b.symbol if s in proposed and s not in original][:args.cap]
                drop=[s for s in reversed(b.symbol.tolist()) if s in original and s not in proposed][:len(new)]
                keep=(set(original)-set(drop))|set(new)
                if len(keep)!=50:
                    raise ValueError(f'candidate selection has {len(keep)} names on {day}')
                selected.extend((day,s) for s in keep)
            selected=pd.DataFrame(selected,columns=['date','symbol']).assign(selected=True)
            merged=merged.merge(selected,on=['date','symbol'],how='left',validate='one_to_one')
            merged['score_long']=np.where(merged.selected.fillna(False),1.,0.)
        for cost in (10.,30.):
            c,_=replay(merged,dates,(50,0,1.,0.),cost_bps=cost)
            b,_=replay(base,dates,(50,0,1.,0.),cost_bps=cost)
            diff=c.net.to_numpy()-b.net.to_numpy()
            key=f'{name}@{cost:.0f}'
            reports[key]=dict(paired=paired_stats(c.net,b.net,dates=dates),
                candidate=perf_summary(c.net),control=perf_summary(b.net),
                years={str(y):float(diff[dates.year==y].mean()*1e4) for y in sorted(set(dates.year))})
            weekly.append(pd.DataFrame(dict(date=dates,comparison=key,candidate=c.net,control=b.net,diff=diff)))
    args.out.mkdir(parents=True)
    (args.out/'metrics.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    pd.concat(weekly,ignore_index=True).to_parquet(args.out/'weekly.parquet',index=False)


if __name__=='__main__':
    main()
