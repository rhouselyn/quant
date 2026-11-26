"""Explore capped membership changes using already-frozen OOF ranker scores."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import build_proxy_panel, evaluation_dates, replay, replay_dates
from r1111_common import paired_stats, perf_summary


def main():
    batch=ROOT/'outputs/weekly_followup_v1'
    data=ROOT/'outputs/weekly_architecture_v1/dev_data'
    out=batch/'eval/R50_capped_exploratory'
    if out.exists():
        raise FileExistsError(out)
    original=pd.read_parquet(batch/'cache/B0_s42_e3_embeddings.parquet')
    original['date']=pd.to_datetime(original.date)
    ranked=pd.read_parquet(batch/'eval/R50_B0_s42_v2/scores.parquet')
    ranked['date']=pd.to_datetime(ranked.date)
    panel=pd.read_parquet(data/'weekly.parquet')
    panel['date']=pd.to_datetime(panel.date)
    proxy=build_proxy_panel(panel,session_data=pd.read_parquet(batch/'cache/open_sessions.parquet'))
    proxy['short_ok']=False
    base=original[['date','symbol','score']].rename(columns={'score':'score_long'})
    base['score_short']=base.score_long
    base=proxy.merge(base,on=['date','symbol'],how='left',validate='one_to_one')
    days=replay_dates(evaluation_dates(data))
    days=days[days>=pd.Timestamp('2018-07-01')]
    summaries,weeklies,selection=[],[],[]
    for method in ('linear','mlp'):
        model_scores=ranked[ranked.method.eq(method)]
        for cap in (5,10):
            selected=[]
            replacements=[]
            for day in days:
                a=original[original.date.eq(day)].sort_values(['score','symbol'],ascending=[False,True])
                b=model_scores[model_scores.date.eq(day)].sort_values(['new_score','symbol'],ascending=[False,True])
                original_top=a.head(50).symbol.tolist()
                proposed_top=set(b.head(50).symbol)
                new=[s for s in b.symbol if s in proposed_top and s not in original_top][:cap]
                to_drop=[s for s in reversed(b.symbol.tolist()) if s in original_top and s not in proposed_top][:len(new)]
                chosen=(set(original_top)-set(to_drop))|set(new)
                if len(chosen)!=50:
                    raise ValueError(f'candidate selection has {len(chosen)} names on {day}')
                selected.extend(dict(date=day,symbol=s,selected=True) for s in sorted(chosen))
                replacements.append(len(new))
            selected=pd.DataFrame(selected)
            merged=base.merge(selected,on=['date','symbol'],how='left',validate='one_to_one')
            merged['score_long']=np.where(merged.selected.fillna(False),1.,0.)
            for cost in (10.,30.):
                c,_=replay(merged,days,(50,0,1.,0.),cost_bps=cost)
                b,_=replay(base,days,(50,0,1.,0.),cost_bps=cost)
                diff=c.net.to_numpy()-b.net.to_numpy()
                key=f'{method}/cap{cap}/{cost:.0f}'
                summaries.append(dict(comparison=key,mean_replacements=float(np.mean(replacements)),
                    mean_bps=float(diff.mean()*1e4),gross_bps=float((c.gross_ret-b.gross_ret).mean()*1e4),
                    trading_cost_bps=float((c.trading_cost-b.trading_cost).mean()*1e4),
                    candidate_sharpe=perf_summary(c.net)['sharpe'],parent_sharpe=perf_summary(b.net)['sharpe'],
                    candidate_mdd=perf_summary(c.net)['max_drawdown'],parent_mdd=perf_summary(b.net)['max_drawdown'],
                    **{'paired':paired_stats(c.net,b.net,dates=days)}))
                weeklies.append(pd.DataFrame(dict(date=days,comparison=key,candidate=c.net,control=b.net,diff=diff)))
            selection.append(selected.assign(method=method,cap=cap))
    out.mkdir(parents=True)
    (out/'metrics.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    pd.concat(weeklies,ignore_index=True).to_parquet(out/'weekly.parquet',index=False)
    pd.concat(selection,ignore_index=True).to_parquet(out/'selected.parquet',index=False)


if __name__=='__main__':
    main()
