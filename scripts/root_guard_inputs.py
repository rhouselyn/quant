"""Reuse only sealed pre-trade portfolios and independent direction for limited protection."""
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_decision as baskets
import hybrid_guard_trial as trial
import hybrid_portfolio as book
from hybrid_persistent import O,ROOT,sha,read

ARCH = ROOT/'docs/evidence'
PORT = O/'matched_portfolio_v1/a001'
MARKET = ARCH/'20261213_policy_rebuild'
REFS = {k:PORT for k in ('BASE','TAIL','ROOT','XJOINT','XTREND','XVOTE')}
DEPS = [Path(baskets.__file__),Path(__file__)]
NEEDS = ['policy_rebuild_a001_report','matched_portfolio_a001_report']
PHASES = {'validation':153,'test':295}


def signed(tag,src,items):
    archive = ARCH/('20261214_'+tag)
    files = [archive/'archive.json']
    meta = read(files[0])
    for k in ('summary.json','manifest.json','receipts.json'):
        assert sha(archive/k)==meta[k]
        files.append(archive/k)
        if k!='receipts.json':
            assert sha(src/k)==meta[k]
            files.append(src/k)
    return files+book.locked(src/'summary.json',*(src/f for f in items))


def inputs():
    q = read(PORT/'summary.json')
    assert q['head']=='ROOT' and all(k in q['selected'] for k in ('XJOINT','XTREND','XVOTE'))
    files = signed('matched_portfolio',PORT,[f'{p}_{k}.parquet' for p in PHASES
                        for k in ('scenarios','allocation','intents','weekly')])
    names = ['validation_observations.jsonl','continuous_observations.jsonl']
    for name in names:
        assert sha(MARKET/name)==read(MARKET/'archive.json')[name]
    return files+[MARKET/'archive.json',*[MARKET/k for k in names],
                  ROOT/'docs/research_20261214_matched_portfolio_corrected_results.md']


def observation(phase):
    from types import SimpleNamespace
    src = 'validation' if phase=='validation' else 'continuous'
    legs = {}
    with (MARKET/f'{src}_observations.jsonl').open(encoding='utf-8-sig') as f:
        for line in islice(f,PHASES[phase]):
            q = json.loads(line)
            if q['active']:
                obs = SimpleNamespace(**{key:q[key] for key in ('b0','p6','t2')})
                legs[pd.Timestamp(q['date'])] = baskets.sleeves(obs,'BUDGET')[:2]
    a = pd.read_parquet(PORT/f'{phase}_scenarios.parquet')
    z = a[a.arm.eq('XTREND')].set_index('date').sort_index()
    x = a[a.arm.eq('XJOINT')].set_index('date').loc[z.index]
    assert len(z)==len(legs) and z.index.tolist()==list(legs)
    np.testing.assert_array_equal(x.choose_long,z.choose_long)
    np.testing.assert_allclose(x.hedge,z.floor,atol=1.e-12,rtol=0.)
    assert z.hedge.ge(z.floor).all() and z.hedge.le(.25).all()
    return legs,z


def assemble(phase,arms,legs,z,scenarios):
    refs = list(REFS)
    alloc = pd.read_parquet(PORT/f'{phase}_allocation.parquet')
    holdings = pd.read_parquet(PORT/f'{phase}_intents.parquet')
    root = alloc[alloc.arm.eq('ROOT')].set_index('date')
    active = (root.long_target+root.short_target).gt(0.)
    assert active.index[active].equals(z.index) and len(active)==PHASES[phase]
    np.testing.assert_array_equal(root.loc[active].long_target,z.choose_long.astype(float))
    assert set(scenarios.arm)==set(arms)
    def weights(k,h):
        share = h.where(~z.choose_long,1.-h).reindex(active.index,fill_value=0.)
        a = book.decision(k,active,share,'tail')
        records = [(day,k,side,symbol,float(w*frac)) for day,(buy,sell) in legs.items()
              for side,leg,frac in [(1,buy,share.at[day]),(-1,sell,1.-share.at[day])]
              if frac>0. for symbol,w in leg.items()]
        return a,pd.DataFrame(records,columns=['date','arm','side','symbol','target'])
    def clean(q):
        return q[q.target.gt(1.e-12)].set_index(['date','symbol','side'],verify_integrity=True).target.sort_index()
    for k,h in [('XJOINT',z.floor),('XTREND',z.hedge)]:
        _,reproduced = weights(k,h)
        pd.testing.assert_series_equal(clean(reproduced),clean(holdings[holdings.arm.eq(k)]),
                  check_dtype=False,check_exact=False,atol=1.e-12,rtol=0.)
    plans = [alloc[alloc.arm.isin(refs)]]
    shares = [holdings[holdings.arm.isin(refs)]]
    assert set(plans[0].arm)==set(refs)==set(shares[0].arm)
    for k in arms:
        sub = scenarios[scenarios.arm.eq(k)].set_index('date')
        assert sub.index.equals(z.index) and sub.hedge.between(0.,.25).all()
        alt = sub.hedge.groupby(z.choose_long).transform('mean')
        np.testing.assert_allclose(alt.groupby(z.choose_long).sum(),sub.hedge.groupby(z.choose_long).sum(),
                                   atol=1.e-12,rtol=0.)
        for name,v in ((k,sub.hedge),('MATCH_'+k,alt)):
            a,w = weights(name,v)
            shares.append(w)
            plans.append(a)
    return dict(scenarios=scenarios,allocation=pd.concat(plans,ignore_index=True),
                intents=pd.concat(shares,ignore_index=True))


def diagnose(arms,frames,w):
    result = {}
    for k,z in frames['scenarios'].groupby('arm'):
        result[k] = dict(active=len(z),mean=float(z.hedge.mean()),extra=int((z.hedge-z.floor>1.e-12).sum()),
                         differs=int((z.hedge-z.trend_hedge).abs().gt(1.e-12).sum()))
        for f,_ in book.COSTS:
            q = w[w.fee.eq(f)].pivot(index='date',columns='arm',values='net')
            result[k][str(f)] = {b:float((q[k]-q[b]).mean()*1e4)
                                 for b in ['BASE','XJOINT','XTREND','XVOTE','MATCH_'+k,*arms]}
    return result
