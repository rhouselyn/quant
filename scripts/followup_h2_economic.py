"""Post-hoc delayed second-week stock-selection proxy using frozen H2 scores."""
import json
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import build_proxy_panel,evaluation_dates,replay_dates,fuse_epochs,replay
from r1111_common import paired_stats,perf_summary


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--run',type=Path,default=ROOT/'outputs/weekly_followup_v1/runs/H2_s42_a2')
 parser.add_argument('--epochs',type=int,nargs='+',default=[2,3,4])
 parser.add_argument('--out',type=Path,default=ROOT/'outputs/weekly_followup_v1/eval/H2_s42_second_week_economic_v3')
 args=parser.parse_args()
 r=ROOT/'outputs/weekly_followup_v1';data=ROOT/'outputs/weekly_architecture_v1/dev_data'
 out=args.out
 if out.exists():raise FileExistsError(out)
 raw=pd.read_parquet(args.run/'dev_scores.parquet');raw['date']=pd.to_datetime(raw.date)
 h1=fuse_epochs(raw,args.epochs).rename(columns={'score':'h1'})
 h2=fuse_epochs(raw[['date','symbol','epoch','score_h2']].rename(columns={'score_h2':'score'}),args.epochs).rename(columns={'score':'h2'})
 scores=h1.merge(h2,on=['date','symbol'],validate='one_to_one')
 scores['h1_rank']=scores.groupby('date').h1.rank(method='first',ascending=False)
 scores['h2_rank']=scores.where(scores.h1_rank.le(100)).groupby('date').h2.rank(method='first',pct=True)
 scores['candidate']=np.where(scores.h1_rank.le(100),scores.h2_rank,0.)
 scores.loc[scores.h1.isna(),'candidate']=np.nan
 scores['blend_raw']=(scores.h1+scores.h2)/2
 scores['blend_rank']=scores.where(scores.h1_rank.le(100)).groupby('date').blend_raw.rank(method='first',pct=True)
 scores['blend']=np.where(scores.h1_rank.le(100),scores.blend_rank,0.)
 scores.loc[scores.h1.isna(),'blend']=np.nan
 panel=pd.read_parquet(data/'weekly.parquet');panel['date']=pd.to_datetime(panel.date)
 sessions=pd.read_parquet(r/'cache/open_sessions.parquet');proxy=build_proxy_panel(panel,session_data=sessions)
 proxy['short_ok']=False
 table=evaluation_dates(data);active=pd.DatetimeIndex(pd.to_datetime(table.loc[table.has_market_bar,'anchor']))
 candidate_days=replay_dates(table)
 idx=active.searchsorted(candidate_days,side='right');valid=idx+2<len(active)
 days=candidate_days[valid];nextweeks=active[idx[valid]]
 mapping=pd.DataFrame({'date':days,'decision_next':nextweeks})
 future=proxy.rename(columns={'date':'decision_next'}).merge(mapping,on='decision_next',validate='many_to_one')
 labels=pd.read_parquet(r/'cache/week2_open_labels_v3.parquet',columns=['date','entry_at','exit_at','valid'])
 labels=labels[labels.valid].drop_duplicates('date').set_index('date')
 sessions['week']=pd.to_datetime(sessions.week);opening=sessions.drop_duplicates('week').set_index('week').market_date
 check=future[['date','entry_week','exit_week']].drop_duplicates('date').set_index('date').join(labels[['entry_at','exit_at']],how='inner')
 assert (pd.to_datetime(check.entry_week.map(opening))==pd.to_datetime(check.entry_at)).all()
 assert (pd.to_datetime(check.exit_week.map(opening))==pd.to_datetime(check.exit_at)).all()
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
    weeks.append(pd.DataFrame(dict(date=days,comparison=key,candidate=c.net,control=p.net,diff=c.net-p.net,
        candidate_gross=c.gross_ret,control_gross=p.gross_ret,candidate_turnover=c.turnover,control_turnover=p.turnover)))
 out.mkdir(parents=True);(out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8');pd.concat(weeks).to_parquet(out/'weekly.parquet',index=False)
 print(len(days),'weeks',flush=True)


if __name__=='__main__':main()
