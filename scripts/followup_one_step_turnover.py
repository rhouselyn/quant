"""Time-forward one-step replacement policy on the existing daily ledger."""
import copy
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from eval_weekly_architecture import load_scores, evaluation_dates, replay_dates, fuse_epochs, fuse_seeds
from quant_mvp.hierarchy_data import board_limit
from r1111_common import paired_stats,perf_summary
from weekly_followup_ledger import Ledger


def choose(book, ranking, action):
    ranked=[s for s in ranking if s in book.marks]
    current=[s for s,q in book.shares.items() if q>0]
    if not current:
        return ranked[:20]
    if action=='buffer100':
        desired=[s for s in current if s in ranked[:100]][:20]
        desired += (s for s in ranked if s not in desired)
        return desired[:20]
    keep=list(current)
    to_sell=[s for s in sorted(keep,key=lambda s:ranking.index(s) if s in ranking else len(ranking),
                               reverse=True) if s not in ranked[:20]][:int(action)]
    for s in to_sell:
        keep.remove(s)
    additions=[s for s in ranked[:20] if s not in keep][:len(to_sell)]
    desired=(keep+additions)[:20]
    desired += [s for s in ranked if s not in desired][:max(0,20-len(desired))]
    return desired


def features(book, frame, prior):
    ranking=frame.index.tolist()
    current=[s for s,q in book.shares.items() if q>0]
    score=frame['score']
    top=set(ranking[:20]); held=set(current)
    incoming=[s for s in ranking[:20] if s not in held]
    outgoing=[s for s in current if s not in top and s in score.index]
    gap=(float(score.loc[incoming[:4]].mean())-float(score.loc[outgoing].mean())
         if incoming and outgoing else 0.)
    nav=book.nav()
    positions=np.array([q*book.marks[s]/nav for s,q in book.shares.items()])
    persistence=[]
    for prev in prior[-4:]:
        both=score.to_frame('now').join(prev.rename('prior'),how='inner').dropna()
        if len(both)>10:
            corr=both['now'].corr(both['prior'],method='spearman')
            if np.isfinite(corr):persistence.append(float(corr))
    pending=sum(abs(book.targets[s]-book.shares.get(s,0.))>1e-9 for s in book.targets)
    vals=[len(top & held)/20,len(incoming)/20,gap,len(current)/20,
          book.cash/nav,pending/20,float(np.square(positions).sum()),
          float(np.mean(persistence)) if persistence else 0.,
          float(np.std(persistence)) if persistence else 0.,
          float(np.mean([ranking.index(s) if s in ranking else len(ranking) for s in current]))/580 if current else 0.]
    return np.nan_to_num(np.asarray(vals,dtype=np.float64),nan=0.,posinf=0.,neginf=0.)


def transition(book, ranking, action, quotes):
    desired=choose(book,ranking,action)
    book.set_targets({s:1/20 for s in desired},lot=1)
    start=book.nav(); offset=len(book.events)
    for day,q in quotes:
        needed=book.targets.keys() | book.shares.keys()
        book.step(str(day.date()),{s:q[s] for s in needed if s in q},calendar_days=1)
    fills=book.events[offset:]
    turnover=sum(abs(e['filled'])*e['price'] for e in fills if e['filled'])/start
    return book.nav()/start-1,turnover


def clone_ledger(book):
    clone=copy.copy(book)
    clone.shares=book.shares.copy();clone.marks=book.marks.copy();clone.targets=book.targets.copy()
    clone.events=[]
    return clone


def fit(rows, cutoff):
    selected=[r for r in rows if r['exit']<cutoff]
    if len({r['date'] for r in selected})<20:
        raise ValueError('fewer than 20 mature training weeks')
    x=np.stack([r['x'] for r in selected]); y=np.stack([r['y'] for r in selected])
    mu=x.mean(0);std=x.std(0)+1e-6; z=(x-mu)/std
    # Four states per week, scaled to one total observation per week.
    z=np.column_stack([np.ones(len(z)),z]); weight=np.array([1/sum(v['date']==r['date'] for v in selected) for r in selected])
    penalty=np.eye(z.shape[1])*10.;penalty[0,0]=0.
    beta=np.linalg.solve(z.T@(z*weight[:,None])+penalty,z.T@(y*weight[:,None]))
    return mu,std,beta,len({r['date'] for r in selected})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['validation','history'],default='validation')
    args=parser.parse_args()
    batch=ROOT/'outputs/weekly_followup_v1'
    data=ROOT/('outputs/weekly_architecture_v1/dev_data' if args.phase=='validation'
               else 'data/sw_580_observed_features_2000_fri_path30')
    out=batch/'eval'/('one_step_turnover_v2' if args.phase=='validation' else 'one_step_turnover_history_v1')
    if out.exists():raise FileExistsError(out)
    windows=[[2,3,4],[1,2,3],[5,6,7]]
    if args.phase=='validation':
        scores=load_scores([ROOT/f'outputs/weekly_architecture_v1/runs/B0_s{s}' for s in (42,43,44)],windows,data)
    else:
        frames=[]
        for seed,window in zip((42,43,44),windows):
            f=pd.read_parquet(ROOT/f'outputs/weekly_architecture_v1/eval/history_B0_s{seed}/history_scores.parquet')
            f['date']=pd.to_datetime(f.date);frames.append(fuse_epochs(f,window))
        scores=fuse_seeds(frames)
    signal={d:g.dropna(subset=['score']).sort_values(['score','symbol'],ascending=[False,True]).set_index('symbol')
            for d,g in scores.groupby('date')}
    panel=pd.read_parquet(data/'weekly.parquet',columns=['date','symbol','close']);panel['date']=pd.to_datetime(panel.date)
    date_table=evaluation_dates(data);dates=replay_dates(date_table)
    if args.phase=='history':dates=dates[dates>=pd.Timestamp('2021-01-08')]
    active=pd.DatetimeIndex(pd.to_datetime(date_table.loc[date_table.has_market_bar,'anchor']))
    final_end=active[active.searchsorted(dates[-1],side='right')]
    closes={d:g.set_index('symbol').close for d,g in panel.groupby('date')}
    symbols=sorted(panel.symbol.unique());raw=[]
    for symbol in symbols:
        p=pd.read_parquet(ROOT/f'data/sw_file_20/raw_ak2000/{symbol}.parquet');p['date']=pd.to_datetime(p.date)
        p=p.sort_values('date');p=p.loc[(p.volume>0)&(p.close>0)&(p.open>0)].copy();p['previous_close']=p.close.shift(1)
        raw.append(p[(p.date>=dates[0]-pd.Timedelta(days=10))&(p.date<=dates[-1]+pd.Timedelta(days=14))])
    daily=pd.concat(raw,ignore_index=True);sessions=pd.DatetimeIndex(sorted(daily.date.unique()))
    limits=board_limit(symbols,sessions); si={s:i for i,s in enumerate(symbols)};di={d:i for i,d in enumerate(sessions)}
    groups={d:g.set_index('symbol') for d,g in daily.groupby('date',sort=True)}
    books={(cost,kind):Ledger(1000000,fee_bps=cost,annual_borrow=0)
           for cost in (10,30) for kind in ('0','2','4','buffer100','policy')}
    folds=pd.to_datetime(['2018-07-01','2019-01-01','2019-07-01','2020-01-01','2020-07-01']
                         if args.phase=='validation' else ['2021-01-08'])
    fit_rows={10:[],30:[]};models={};rows=[];trained=[]; prior=[]
    if args.phase=='history':
        states=pd.read_parquet(batch/'eval/one_step_turnover_v2/fit_states.parquet')
        for r in states.itertuples():
            fit_rows[r.cost].append(dict(date=r.date,exit=r.exit,x=np.asarray(r.x),y=np.asarray(r.y)))
    for idx,day in enumerate(dates):
        end=dates[idx+1] if idx+1<len(dates) else final_end
        frame=signal[day];ranking=frame.index.tolist()
        for book in books.values():
            for sym in set(ranking[:100])|set(book.shares):
                price=closes[day].get(sym,np.nan)
                if np.isfinite(price) and price>0:book.marks[sym]=float(price)
        quotes=[]
        for session in sessions[(sessions>day)&(sessions<=end)]:
            q={}
            for sym,row in groups[session].iterrows():
                if not (row.volume>0 and row.open>0 and row.close>0 and row.previous_close>0):continue
                gap=row.open/row.previous_close-1;lim=limits[di[session],si[sym]]
                q[sym]=dict(open=float(row.open),mark=float(row.close),can_buy=gap<lim,can_sell=gap>-lim)
            quotes.append((session,q))
        fold=sum(day>=f for f in folds)-1
        for cost in (10,30):
            if fold>=0 and (cost not in models or models[cost][0]!=fold):
                mu,std,beta,n=fit(fit_rows[cost],folds[fold]);models[cost]=(fold,mu,std,beta)
                trained.append(dict(cost=cost,fold=fold,cutoff=str(folds[fold].date()),fit_weeks=n))
            for kind in ('0','2','4','buffer100'):
                book=books[cost,kind]
                if args.phase=='validation':
                    x=features(book,frame,prior);cf=[]
                    for action in ('0','2','4'):
                        sim=clone_ledger(book);reward,_=transition(sim,ranking,action,quotes);cf.append(np.log1p(reward))
                    fit_rows[cost].append(dict(date=day,exit=end,x=x,y=(np.array(cf[1:])-cf[0])*1e4))
                reward,turn=transition(book,ranking,kind,quotes)
                rows.append(dict(date=day,method=kind,cost=cost,net=reward,turnover=turn,action=kind))
            policy=books[cost,'policy'];x=features(policy,frame,prior)
            if fold<0: action='buffer100'
            else:
                _,mu,std,beta=models[cost];pred=np.r_[1.,(x-mu)/std]@beta
                action=('0','2','4')[int(np.argmax(np.r_[0.,pred]))]
            reward,turn=transition(policy,ranking,action,quotes)
            rows.append(dict(date=day,method='policy',cost=cost,net=reward,turnover=turn,action=action))
        prior.append(frame.score.copy());prior=prior[-4:]
    weekly=pd.DataFrame(rows);weekly=weekly[weekly.date>=folds[0]].copy();metrics={}
    previous=batch/'eval/one_step_turnover_v1/weekly.parquet'
    if args.phase=='validation' and previous.exists():
        a=weekly.sort_values(['date','cost','method']).reset_index(drop=True)
        b=pd.read_parquet(previous).sort_values(['date','cost','method']).reset_index(drop=True)
        assert a[['date','cost','method','action']].equals(b[['date','cost','method','action']])
        np.testing.assert_allclose(a.net,b.net,rtol=1e-10,atol=1e-10)
    ref='turnover_rules_v6' if args.phase=='validation' else 'turnover_rules_history_v6'
    reference=pd.read_parquet(batch/'eval'/ref/'weekly.parquet')
    for cost in (10,30):
        for kind,original in [('0','swap0'),('2','swap2'),('4','swap4'),('buffer100','buffer100')]:
            a=weekly[(weekly.cost==cost)&(weekly.method==kind)].set_index('date').sort_index()
            b=reference[(reference.cost_bps==cost)&(reference.method==original)].set_index('date').sort_index().loc[a.index]
            np.testing.assert_allclose(a.net,b.net,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(a.turnover,b.turnover,rtol=1e-10,atol=1e-10)
    for cost in (10,30):
        c=weekly[(weekly.cost==cost)&(weekly.method=='policy')].set_index('date').sort_index()
        for method in ('0','2','4','buffer100'):
            b=weekly[(weekly.cost==cost)&(weekly.method==method)].set_index('date').sort_index();assert c.index.equals(b.index)
            metrics[f'policy_vs_{method}@{cost}']=dict(paired=paired_stats(c.net,b.net,dates=c.index),
                candidate=perf_summary(c.net),control=perf_summary(b.net),
                candidate_turnover=float(c.turnover.mean()),control_turnover=float(b.turnover.mean()),
                action_counts=c.action.value_counts().to_dict())
    out.mkdir(parents=True);weekly.to_parquet(out/'weekly.parquet',index=False)
    if args.phase=='validation':
        pd.DataFrame([dict(cost=cost,date=r['date'],exit=r['exit'],x=r['x'],y=r['y'])
                      for cost in (10,30) for r in fit_rows[cost]]).to_parquet(out/'fit_states.parquet',index=False)
    pd.DataFrame(trained).to_csv(out/'folds.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(f'{len(weekly)} out-of-fold weekly accounts -> {out}',flush=True)


if __name__=='__main__':main()
