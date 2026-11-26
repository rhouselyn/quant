"""Delayed H2 ranking replay on a frozen validation or historical score file."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import build_proxy_panel,evaluation_dates,replay_dates,fuse_epochs,replay
from r1111_common import paired_stats,perf_summary


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--scores',type=Path,required=True);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--sessions',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--history',action='store_true');args=parser.parse_args()
 if args.out.exists():raise FileExistsError(args.out)
 raw=pd.read_parquet(args.scores);raw['date']=pd.to_datetime(raw.date)
 h1=fuse_epochs(raw,[2,3,4]).rename(columns={'score':'h1'});h2=fuse_epochs(raw[['date','symbol','epoch','score_h2']].rename(columns={'score_h2':'score'}),[2,3,4]).rename(columns={'score':'h2'})
 scores=h1.merge(h2,on=['date','symbol'],validate='one_to_one');scores['h1_rank']=scores.groupby('date').h1.rank(method='first',ascending=False)
 scores['h2_rank']=scores.where(scores.h1_rank.le(100)).groupby('date').h2.rank(method='first',pct=True)
 scores['blend_raw']=(scores.h1+scores.h2)/2;scores['blend_rank']=scores.where(scores.h1_rank.le(100)).groupby('date').blend_raw.rank(method='first',pct=True)
 for name,col in [('candidate','h2_rank'),('blend','blend_rank')]:
  scores[name]=np.where(scores.h1_rank.le(100),scores[col],0.);scores.loc[scores.h1.isna(),name]=np.nan
 panel=pd.read_parquet(args.data/'weekly.parquet');panel['date']=pd.to_datetime(panel.date);sessions=pd.read_parquet(args.sessions)
 proxy=build_proxy_panel(panel,session_data=sessions);proxy['short_ok']=False;table=evaluation_dates(args.data)
 active=pd.DatetimeIndex(pd.to_datetime(table.loc[table.has_market_bar,'anchor']));days=replay_dates(table)
 if args.history:days=days[days>=pd.Timestamp('2021-01-08')]
 idx=active.searchsorted(days,side='right');valid=idx+2<len(active);days=days[valid];nextweeks=active[idx[valid]]
 mapping=pd.DataFrame({'date':days,'decision_next':nextweeks});future=proxy.rename(columns={'date':'decision_next'}).merge(mapping,on='decision_next',validate='many_to_one')
 def make(key):
  s=scores[['date','symbol',key]].rename(columns={key:'score_long'}).copy();s['score_short']=s.score_long
  return future.merge(s,on=['date','symbol'],how='left',validate='one_to_one')
 b=make('h1');metrics={};weeks=[]
 for method in ('candidate','blend'):
  a=make(method)
  for n in (20,50):
   for cost in (10.,30.):
    c,_=replay(a,days,(n,0,1.,0.),cost_bps=cost);p,_=replay(b,days,(n,0,1.,0.),cost_bps=cost)
    key=f'{method}/top{n}@{int(cost)}';metrics[key]=dict(paired=paired_stats(c.net,p.net,dates=days),candidate=perf_summary(c.net),control=perf_summary(p.net))
    weeks.append(pd.DataFrame(dict(date=days,comparison=key,candidate=c.net,control=p.net,diff=c.net-p.net,candidate_gross=c.gross_ret,control_gross=p.gross_ret,candidate_turnover=c.turnover,control_turnover=p.turnover)))
 args.out.mkdir(parents=True);(args.out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8');pd.concat(weeks).to_parquet(args.out/'weekly.parquet',index=False)
 print(len(days),'weeks',flush=True)


if __name__=='__main__':main()
