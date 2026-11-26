"""Post-hoc full-validation scan of every existing seed-42 architecture."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import (BOOKS,DEV_CUT,attach_short_eligibility,build_proxy_panel,
    evaluation_dates,load_scores,read_short_snapshots,replay,replay_dates)
from r1111_common import perf_summary


def main():
    batch=ROOT/'outputs/weekly_followup_v1';data=ROOT/'outputs/weekly_architecture_v1/dev_data'
    runs=ROOT/'outputs/weekly_architecture_v1/runs';out=batch/'eval/full_validation_rescan_s42'
    if out.exists():raise FileExistsError(out)
    proxy=attach_short_eligibility(build_proxy_panel(pd.read_parquet(data/'weekly.parquet'),
        session_data=pd.read_parquet(batch/'cache/open_sessions.parquet')),read_short_snapshots(DEV_CUT))
    dates=replay_dates(evaluation_dates(data));covered={}
    for venue,suffix in [('SZ','.SZ'),('SH','.SS')]:
        covered[venue]=set(proxy.loc[proxy.symbol.str.endswith(suffix)&proxy.short_snapshot.notna(),'date'])
    scopes=[('long',dates,None,('L20','L40')),('short_SZ',dates[dates.isin(covered['SZ'])],'SZ',('S10','LS50')),
            ('short_both',dates[(dates.year==2020)&dates.isin(covered['SZ']&covered['SH'])],'both',('S10','LS50'))]
    baseline=load_scores([runs/'B0_s42'],[[2,3,4]],data)
    names=['A2','C3','CS','F','G256','H32','JOIN_CS_P64','P64','Q0','Q2','W20','W80']
    rows=[];weekly=[]
    for name in names:
        candidate=load_scores([runs/f'{name}_s42'],[[2,3,4]],data)
        for scope,days,venue,books in scopes:
            source=proxy[proxy.date.isin(days)].copy()
            if venue=='SZ':source['short_ok'] &= source.symbol.str.endswith('.SZ')
            def make(long_,short_):
                a=long_.rename(columns={'score':'score_long'}).merge(short_.rename(columns={'score':'score_short'}),on=['date','symbol'],validate='one_to_one')
                return source.merge(a,on=['date','symbol'],how='left',validate='one_to_one')
            a=make(candidate,candidate);b=make(baseline,baseline);routed=make(baseline,candidate)
            for book in books:
                for cost in (10.,30.):
                    for style,x in ([('full',a),('B0long',routed)] if book=='LS50' else [('full',a)]):
                        c,_=replay(x,days,BOOKS[book],cost_bps=cost);p,_=replay(b,days,BOOKS[book],cost_bps=cost)
                        delta=c.net.to_numpy()-p.net.to_numpy();cs=perf_summary(c.net);ps=perf_summary(p.net)
                        row=dict(arm=name,scope=scope,book=book,style=style,cost=int(cost),weeks=len(days),
                            mean_bps=float(delta.mean()*1e4),candidate_sharpe=cs['sharpe'],control_sharpe=ps['sharpe'],
                            candidate_mdd=cs['max_drawdown'],control_mdd=ps['max_drawdown'])
                        for year in (2018,2019,2020):
                            subset=delta[days.year==year];row[str(year)+'_bps']=float(subset.mean()*1e4) if len(subset) else None
                        rows.append(row);weekly.append(pd.DataFrame(dict(date=days,arm=name,scope=scope,book=book,style=style,cost=int(cost),candidate=c.net,control=p.net,diff=delta)))
        print(name,'done',flush=True)
    out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.concat(weekly,ignore_index=True).to_parquet(out/'weekly.parquet',index=False)
    (out/'README.json').write_text(json.dumps(dict(protocol='post-hoc scan; seed 42 fixed epochs 2,3,4',
        baseline='B0 seed42 same epochs',universe='2026 snapshot retrospective',validation='2018-2020',
        short_both='2020 covered only',costs_bps=[10,30]),indent=2),encoding='utf-8')


if __name__=='__main__':main()
