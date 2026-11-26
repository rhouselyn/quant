"""Replay fixed long-only slot changes with a stateful daily ledger."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'src'))
from eval_weekly_architecture import load_scores, evaluation_dates, replay_dates, fuse_epochs, fuse_seeds
from quant_mvp.hierarchy_data import board_limit
from r1111_common import paired_stats, perf_summary
from weekly_followup_ledger import Ledger


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['validation','history'],default='validation')
    parser.add_argument('--arm',choices=['B0','W80'],default='B0')
    args=parser.parse_args()
    batch=ROOT/'outputs/weekly_followup_v1'
    data=(ROOT/'outputs/weekly_architecture_v1/dev_data' if args.phase=='validation'
          else ROOT/'data/sw_580_observed_features_2000_fri_path30')
    dirname = 'turnover_rules_v6' if args.phase=='validation' else 'turnover_rules_history_v6'
    out=batch/'eval'/(dirname if args.arm=='B0' else f'{dirname}_{args.arm}')
    if out.exists():
        raise FileExistsError(out)
    windows=[[2,3,4],[1,2,3],[5,6,7]]
    if args.phase=='validation':
        scores=load_scores([ROOT/f'outputs/weekly_architecture_v1/runs/{args.arm}_s{s}' for s in (42,43,44)],
                           windows,data)
    else:
        frames=[]
        for seed,window in zip((42,43,44),windows):
            prefix='history' if args.arm=='B0' else 'histall'
            frame=pd.read_parquet(ROOT/f'outputs/weekly_architecture_v1/eval/{prefix}_{args.arm}_s{seed}/history_scores.parquet')
            frame['date']=pd.to_datetime(frame.date)
            frames.append(fuse_epochs(frame,window))
        scores=fuse_seeds(frames)
    panel=pd.read_parquet(data/'weekly.parquet',columns=['date','symbol','close'])
    panel['date']=pd.to_datetime(panel.date)
    date_table=evaluation_dates(data)
    dates=replay_dates(date_table)
    if args.phase=='history':
        dates=dates[dates>=pd.Timestamp('2021-01-08')]
    active=pd.DatetimeIndex(pd.to_datetime(date_table.loc[date_table.has_market_bar,'anchor']))
    final_end=active[active.searchsorted(dates[-1],side='right')]
    symbols=sorted(panel.symbol.unique())
    raw=[]
    for symbol in symbols:
        p=pd.read_parquet(ROOT/f'data/sw_file_20/raw_ak2000/{symbol}.parquet')
        p['date']=pd.to_datetime(p.date)
        p=p.sort_values('date')
        p=p.loc[(p.volume>0)&(p.close>0)&(p.open>0)].copy()
        p['previous_close']=p.close.shift(1)
        raw.append(p[(p.date>=dates[0]-pd.Timedelta(days=10)) &
                     (p.date<=dates[-1]+pd.Timedelta(days=14))])
    daily=pd.concat(raw,ignore_index=True)
    sessions=pd.DatetimeIndex(sorted(daily.date.unique()))
    limits=board_limit(symbols,sessions)
    symbol_idx={s:i for i,s in enumerate(symbols)}
    day_idx={d:i for i,d in enumerate(sessions)}
    groups={day:g.set_index('symbol') for day,g in daily.groupby('date',sort=True)}
    signal={d:g.dropna(subset=['score']).sort_values(['score','symbol'],ascending=[False,True])
            for d,g in scores.groupby('date')}
    closes={d:g.set_index('symbol').close for d,g in panel.groupby('date')}
    ledger={(cost,name):Ledger(1000000,fee_bps=cost,annual_borrow=0)
            for cost in (10,30) for name in ('full','swap0','swap2','swap4','buffer100')}
    result=[]
    for idx,day in enumerate(dates):
        period_end=dates[idx+1] if idx+1<len(dates) else final_end
        ranking=signal[day].symbol.tolist()
        for (_,name),book in ledger.items():
            for sym in set(ranking[:100]) | set(book.shares):
                price=closes[day].get(sym,np.nan)
                if np.isfinite(price) and price>0:
                    book.marks[sym]=float(price)
            ranked=[s for s in ranking if s in book.marks]
            current=[s for s,q in book.shares.items() if q>0]
            if not current or name=='full':
                desired=ranked[:20]
            elif name=='buffer100':
                desired=[s for s in current if s in ranked[:100]][:20]
                desired+=(s for s in ranked if s not in desired)
                desired=desired[:20]
            else:
                k=int(name[-1])
                keep=list(current)
                to_sell=[s for s in sorted(keep,key=lambda s:ranking.index(s) if s in ranking else len(ranking),
                                           reverse=True) if s not in ranked[:20]][:k]
                for s in to_sell:
                    keep.remove(s)
                additions=[s for s in ranked[:20] if s not in keep][:len(to_sell)]
                desired=(keep+additions)[:20]
                desired += [s for s in ranked if s not in desired][:max(0,20-len(desired))]
            book.set_targets({s:1/20 for s in desired},lot=1)
        start={name:book.nav() for name,book in ledger.items()}
        event_offsets={name:len(book.events) for name,book in ledger.items()}
        for session in sessions[(sessions>day)&(sessions<=period_end)]:
            prices=groups[session]
            for book in ledger.values():
                quotes={}
                for sym in book.targets.keys() | book.shares.keys():
                    if sym not in prices.index:
                        continue
                    row=prices.loc[sym]
                    if isinstance(row,pd.DataFrame):
                        raise ValueError(f'duplicate daily quote {session}/{sym}')
                    if not (row.volume>0 and row.open>0 and row.close>0 and row.previous_close>0):
                        continue
                    gap=row.open/row.previous_close-1
                    limit=limits[day_idx[session],symbol_idx[sym]]
                    quotes[sym]=dict(open=float(row.open),mark=float(row.close),
                                     can_buy=gap<limit,can_sell=gap>-limit)
                book.step(str(session.date()),quotes,calendar_days=1)
        for (cost,name),book in ledger.items():
            fills=book.events[event_offsets[(cost,name)]:]
            turnover=sum(abs(e['filled'])*e['price'] for e in fills if e['filled'])/start[(cost,name)]
            result.append(dict(date=day,exit_at=period_end,method=name,cost_bps=cost,
                net=book.nav()/start[(cost,name)]-1,turnover=turnover,
                blocked=sum(e['reason']=='unavailable' for e in fills),nav=book.nav(),
                holdings=sum(q>0 for q in book.shares.values()),
                pending=sum(abs(book.targets[s]-book.shares.get(s,0.))>1e-9 for s in book.targets),
                cash_fraction=book.cash/book.nav(),
                gross_exposure=sum(abs(q)*book.marks[s] for s,q in book.shares.items())/book.nav()))
    weekly=pd.DataFrame(result)
    metrics={}
    for (cost,name),group in weekly.groupby(['cost_bps','method']):
        base=weekly[weekly.method.eq('full')&weekly.cost_bps.eq(cost)].set_index('date').sort_index()
        group=group.set_index('date').sort_index()
        assert group.index.equals(base.index)
        metrics[f'{name}@{cost}']=dict(paired=paired_stats(group.net,base.net,dates=group.index),
            performance=perf_summary(group.net),turnover=float(group.turnover.mean()),
            blocked=int(group.blocked.sum()),mean_holdings=float(group.holdings.mean()),
            mean_cash_fraction=float(group.cash_fraction.mean()),
            mean_gross_exposure=float(group.gross_exposure.mean()),
            mean_pending=float(group.pending.mean()),
            year_bps={str(y):float((group.net[group.index.year==y]-base.net[base.index.year==y]).mean()*1e4)
                      for y in sorted(set(group.index.year))})
    out.mkdir(parents=True)
    weekly.to_parquet(out/'weekly.parquet',index=False)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(f'{len(weekly)} weekly accounts -> {out}',flush=True)


if __name__=='__main__':
    main()
