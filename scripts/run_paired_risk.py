"""Paired multi-metric path sensitivity without re-trading or changing the studied windows."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, read, save, sha, cached, publish

ORIGIN = O/'sleeve_factorial_v1/a001'
ARMS = ('BASE','TAIL','T2','TAIL_T2','Q','QUORUM','Q_T2','Q_TAIL_T2')
COMPARISONS = [(k,'BASE') for k in ARMS[1:]]+[(k,'TAIL') for k in ('TAIL_T2','QUORUM','Q_TAIL_T2')]
BASIC = ('cagr','bp','sharpe','dd')
GAPS = ('annual_pp','bp','sharpe','dd_saved_pp')
MULT = np.array([100.,1.,1.,-100.])
STRIDES = (4,8,13)
PHASES = ('validation','test')
PROTOCOL = ROOT/'docs/research_20261213_paired_risk_protocol.md'


def inputs():
    old = ROOT/'docs/evidence/20261213_sleeve_factorial/summary.json'
    assert sha(old)==sha(ORIGIN/'summary.json')
    return [old]+book.locked(ORIGIN/'summary.json',*[ORIGIN/f'{p}_weekly.parquet' for p in PHASES])


def blocks(n,length):
    k = (n+length-1)//length
    b = np.random.default_rng(42).integers(0,n,(5000,k,1))
    return ((b+np.arange(length))%n).reshape(5000,-1)[:,:n]


def statistics(r,days):
    assert r.ndim==2 and r.shape[1]>=2 and (r>-1).all() and (days>0).all()
    wealth = np.cumsum(np.log1p(r),axis=1)
    peaks = np.maximum(0.,np.maximum.accumulate(wealth,axis=1))
    dd = -np.expm1(np.min(wealth-peaks,axis=1))
    annual = np.expm1(wealth[:,-1]*365.2425/days.sum(1))
    mean = r.mean(1)
    sd = r.std(1,ddof=1)
    sharpe = np.divide(mean*np.sqrt(52),sd,where=sd>1e-12,out=np.zeros_like(sd))
    return np.column_stack([annual,mean*1e4,sharpe,dd])


def accounts(phase):
    g = pd.read_parquet(ORIGIN/f'{phase}_weekly.parquet')
    source = read(ORIGIN/'summary.json')[phase+'_metrics']
    prior = {(k['arm'],k['fee']):k for k in source if k['period']=='all'}
    assert not g.duplicated(['date','arm','fee']).any() and set(g.arm)==set(ARMS)
    np.testing.assert_allclose(g.net,g.gross_ret-g.trading_cost-g.borrow_cost,atol=1e-12,rtol=0)
    dates = g[['date','entry_at','exit_at']].drop_duplicates().sort_values('date')
    assert dates.date.is_unique and len(dates)==(153 if phase=='validation' else 295)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    days = (dates.exit_at-dates.entry_at).dt.total_seconds().to_numpy()/86400
    frame = g.pivot(index='date',columns=['arm','fee'],values='net').sort_index()
    assert list(frame.index)==list(dates.date) and frame.notna().all().all()
    for k in frame:
        exact = statistics(frame[k].to_numpy()[None,:],days[None,:])[0]
        np.testing.assert_allclose(exact,[prior[k][name] for name in BASIC],atol=1e-12,rtol=0)
    return frame,days,prior


def diff(a,b):
    return (a-b)*MULT


def preflight():
    np.testing.assert_array_equal(blocks(295,8),book.blocks(295))
    path = np.array([[-.05,-.15,.28,-.03],[.04,.04,.04,.04]])
    s = statistics(path,np.full((2,4),7.))
    np.testing.assert_allclose(s[:,3],[1-.95*.85,0.],atol=1e-12)
    np.testing.assert_allclose(s[:,1],[125.,400.],atol=1e-12)
    assert diff(s[1],s[0])[3]>0 and s[1,2]==0.
    sizes = {phase:len(accounts(phase)[0]) for phase in PHASES}
    save(OUT/'ready.json',dict(weeks=sizes,synthetic=True,same_blocks=True))


def analyze(frame,days,prior,length):
    idx = blocks(len(days),length)
    lengths = days[idx]
    observed = {k:np.array([prior[k][f] for f in BASIC]) for k in frame}
    sampled = {k:statistics(frame[k].to_numpy()[idx],lengths) for k in frame}
    result = []
    for arm,base in COMPARISONS:
        joint = np.ones(len(idx),bool)
        for tier,_ in book.COSTS:
            x = diff(sampled[arm,tier],sampled[base,tier])
            joint &= (x>1e-10).all(1)
        for tier,_ in book.COSTS:
            x = diff(sampled[arm,tier],sampled[base,tier])
            lo,hi = np.quantile(x,[.025,.975],axis=0)
            exact = diff(observed[arm,tier],observed[base,tier])
            if length==8:
                key = 'ci' if base=='BASE' else 'tail_ci'
                np.testing.assert_allclose([lo[1],hi[1]],prior[arm,tier][key],atol=1e-10,rtol=0)
            row = dict(arm=arm,base=base,fee=tier,length=length,joint=float(joint.mean()),
                       individual=float((x>1e-10).all(1).mean()),all_support=bool((lo>1e-10).all()))
            for j,k in enumerate(GAPS):
                row.update({k:float(exact[j]),k+'_lower':float(lo[j]),k+'_upper':float(hi[j])})
            result.append(row)
    return pd.DataFrame(result)


def delete_year(frame,days):
    dates = frame.index
    data = []
    for year in sorted(dates.year.unique()):
        mask = dates.year!=year
        path = {k:statistics(frame.loc[mask,k].to_numpy()[None,:],days[mask][None,:])[0] for k in frame}
        for arm,base in COMPARISONS:
            for tier,_ in book.COSTS:
                d = diff(path[arm,tier],path[base,tier])
                data.append(dict(year=int(year),weeks=int(mask.sum()),arm=arm,base=base,fee=tier,
                                 **dict(zip(GAPS,d))))
    return pd.DataFrame(data)


def compute(phase):
    frame,days,prior = accounts(phase)
    pieces = []
    for length in STRIDES:
        path = OUT/f'{phase}_{length}.parquet'
        pieces.append(cached(path,lambda:analyze(frame,days,prior,length)))
        print(phase,'verified',length,flush=True)
    data = pd.concat(pieces,ignore_index=True).assign(phase=phase)
    save(OUT/f'{phase}_paths.parquet',data)
    save(OUT/f'{phase}_years.parquet',delete_year(frame,days).assign(phase=phase))


def report():
    def gather(field):
        return pd.concat([pd.read_parquet(OUT/f'{phase}_{field}.parquet') for phase in PHASES],ignore_index=True)
    r,y = gather('paths'),gather('years')
    assert len(r)==len(COMPARISONS)*len(STRIDES)*4 and len(y)==len(COMPARISONS)*2*9
    assert not r.duplicated(['arm','base','fee','phase','length']).any()
    evidence = []
    for (k,base),g in r.groupby(['arm','base']):
        a = y[y.arm.eq(k)&y.base.eq(base)]
        evidence.append(dict(arm=k,base=base,all_intervals=bool(g.all_support.all()),
                        all_deleted_years=bool((a[list(GAPS)]>1e-10).all().all())))
    files = {p.name:sha(p) for p in OUT.iterdir() if p.suffix=='.parquet' or p.name=='ready.json'}
    save(OUT/'summary.json',dict(support=evidence,intervals=r.to_dict('records'),years=y.to_dict('records'),files=files))
    print('done',len(evidence),'comparisons',flush=True)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],
            validation=['validation_paths.parquet','validation_years.parquet'],
            history=['test_paths.parquet','test_years.parquet'],report=['summary.json']),
            ['sleeve_factorial_a001_report'],deps=[Path(book.__file__)],protocol=PROTOCOL)
    else:
        dict(preflight=preflight,validation=lambda:compute('validation'),history=lambda:compute('test'),report=report)[action]()

