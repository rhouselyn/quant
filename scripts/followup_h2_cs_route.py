"""Paired long-head and CS-short routing against cash on matched covered weeks."""
import argparse,json
from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import attach_short_eligibility,build_proxy_panel,evaluation_dates,read_short_snapshots,replay_dates,replay,fuse_epochs
from r1111_common import paired_stats,perf_summary


def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','history'],default='validation');args=p.parse_args()
 r=ROOT/'outputs/weekly_followup_v1';data=ROOT/('outputs/weekly_architecture_v1/dev_data' if args.phase=='validation' else 'data/sw_580_observed_features_2000_fri_path30')
 out=r/'eval'/('H2_CS_route_validation_v1' if args.phase=='validation' else 'H2_CS_route_history_v1')
 if out.exists():raise FileExistsError(out)
 if args.phase=='validation':
  h2=r/'cache/H2_3seed_v3/H2/dev_scores.parquet';other=r/'cache/market_3seed';fname='dev_scores.parquet'
 else:
  h2=r/'cache/H2_3seed_history_v3/H2/history_scores.parquet';other=r/'cache/market_history_3seed';fname='history_scores.parquet'
 def scores(path):
  f=pd.read_parquet(path);f['date']=pd.to_datetime(f.date);return fuse_epochs(f,[2,3,4])
 models={'H2':scores(h2),'B0':scores(other/'B0'/fname),'CS':scores(other/'CS'/fname)}
 panel=pd.read_parquet(data/'weekly.parquet');panel['date']=pd.to_datetime(panel.date)
 proxy=attach_short_eligibility(build_proxy_panel(panel,session_data=pd.read_parquet(r/'cache/open_sessions.parquet')),read_short_snapshots(panel.date.max()+pd.Timedelta(days=1)))
 days=replay_dates(evaluation_dates(data))
 if args.phase=='validation':days=days[days.year==2020]
 else:days=days[days>=pd.Timestamp('2021-01-08')]
 cover={}
 for v,suffix in [('SZ','.SZ'),('SH','.SS')]:cover[v]=set(proxy.loc[proxy.symbol.str.endswith(suffix)&proxy.short_snapshot.notna(),'date'])
 days=days[days.isin(cover['SZ']&cover['SH'])];source=proxy[proxy.date.isin(days)]
 def make(long):
  a=models[long].rename(columns={'score':'score_long'});b=models['CS'].rename(columns={'score':'score_short'});return source.merge(a.merge(b,on=['date','symbol'],validate='one_to_one'),on=['date','symbol'],how='left',validate='one_to_one')
 frames={name:make(name) for name in ('H2','B0')};metrics={};weeks=[]
 for cost in (10,30):
  for borrow in (.08,.12):
   accounts={}
   for name in ('H2','B0'):
    accounts[name+'_CS'],_=replay(frames[name],days,(20,10,.5,.5),cost_bps=cost,borrow_ann=borrow)
    accounts[name+'_cash'],_=replay(frames[name],days,(20,0,.5,0.),cost_bps=cost,borrow_ann=borrow)
   for a,b in [('H2_CS','B0_CS'),('H2_CS','H2_cash'),('B0_CS','B0_cash'),('H2_CS','B0_cash')]:
    c,p=accounts[a],accounts[b];key=f'{a}_vs_{b}@{cost}/{borrow:.2f}';metrics[key]=dict(paired=paired_stats(c.net,p.net,dates=days),candidate=perf_summary(c.net),control=perf_summary(p.net))
    weeks.append(pd.DataFrame(dict(date=days,comparison=key,candidate=c.net,control=p.net,diff=c.net-p.net)))
 ref=json.loads((r/'eval/corrected_baselines_with_cash_v4/metrics.json').read_text())
 for cost in (10,30):
  for borrow in (.08,.12):
   prior=ref[f'{args.phase}/B0+CS/LS50/cash/{cost}/{borrow:.2f}']['paired']['mean_bps']
   actual=metrics[f'B0_CS_vs_B0_cash@{cost}/{borrow:.2f}']['paired']['mean_bps']
   assert abs(prior-actual)<1e-9, f'baseline replay mismatch: {prior} != {actual}'
 out.mkdir(parents=True);(out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8');pd.concat(weeks).to_parquet(out/'weekly.parquet',index=False);print(len(days),'covered weeks',flush=True)


if __name__=='__main__':main()
