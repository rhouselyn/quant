"""A fast conditional signal, a slow trend mandate, and a capped legacy vote."""
from pathlib import Path
import sys
import hashlib

import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, publish, read, save, sha

PREV = O/'scenario_budget_v1/a001'
CONTEXT = O/'market_bar_v1/a001/context.parquet'
CANDIDATES = ['DUAL','CORE','QUORUM']
PROTOCOL = ROOT/'docs/research_20261213_horizon_mandate_protocol.md'
ARMS = ['BASE','TAIL','STATIC','CORE_EQUAL','FAST','SLOW','RAW',*CANDIDATES]


def inputs():
    return (book.sources()+book.locked(PREV/'summary.json',PREV/'signals.parquet')
            +book.locked(PREV/'manifest.json',CONTEXT))


def independent(r,active,signals):
    x = pd.read_parquet(CONTEXT,columns=['bar_ret20','bar_ret60']).sort_index()
    x = x.reindex(active.index,method='ffill',tolerance=pd.Timedelta(days=14))
    assert x.notna().all().all()
    assert signals.index.equals(x.index) and signals.edge.notna().equals(active)
    x['fast'] = signals.edge+(.12-.0835)*7/365
    x['trend'] = x.bar_ret20/20+x.bar_ret60/60
    x['combined'] = (x.fast+x.trend)/2
    prev = {}
    decisions = []
    for date,g in r.groupby('date',sort=True):
        if not active.at[date]:
            decisions.append((np.nan,0.))
            prev = {}
            continue
        def weights(side):
            return {(side,s):v for s,v in g.loc[g.side.eq(side),['symbol','tail']].itertuples(index=False,name=None)}
        def move(new):
            return sum(abs(new.get(k,0.)-prev.get(k,0.)) for k in sorted(new.keys()|prev.keys()))
        long,short = weights(1),weights(-1)
        hurdle = .003*(move(long)-move(short))
        take = float(x.at[date,'combined']>hurdle)
        prev = long if take else short
        decisions.append((hurdle,take))
    x[['hurdle','dual']] = decisions
    return x


def portfolio(x,active,z,arms=ARMS):
    old = z.gt(0).astype(float)
    assert z.notna().equals(active)
    fast,slow = x.fast.gt(0),x.trend.gt(0)
    conflict = (fast==slow)&(fast==x.dual)&(old!=x.dual)&active
    core = .75*old+.25*x.dual
    rules = dict(BASE=old,TAIL=old,STATIC=.75*old+.125,FAST=fast,SLOW=slow,
                 RAW=x.combined.gt(0),DUAL=x.dual,CORE=core,CORE_EQUAL=core,
                 QUORUM=old.where(~conflict,core))
    return pd.concat([book.decision(k,active,rules[k],'equal' if k in ('BASE','CORE_EQUAL') else 'tail')
                      for k in arms],ignore_index=True)


def construct(check=False):
    r,active = book.roster()
    s = pd.read_parquet(PREV/'signals.parquet',columns=['date','edge']).set_index('date')
    x = independent(r,active,s)
    z = book.legacy(active.index)
    a = portfolio(x,active,z)
    if check:
        cut = active.index[75]
        prefix = independent(r[r.date<=cut],active.loc[:cut],s.loc[:cut])
        pd.testing.assert_frame_equal(prefix,x.loc[:cut],check_exact=True)
        flip = portfolio(x,active,-z)
        keep = a.arm.isin(['FAST','SLOW','RAW','DUAL'])
        pd.testing.assert_frame_equal(a[keep],flip[keep],check_exact=True)
        assert set(a.arm)==set(ARMS)
        tape = book.Tape(pd.read_parquet(book.frame_path('validation')),active.index[:18])
        checks = {}
        for arm,g in a[a.date.isin(tape.dates)].groupby('arm'):
            d = book.orders(r[r.date.isin(tape.dates)],g)
            target = tape.dense(d)
            for fee,rate in book.COSTS:
                checks[arm+str(fee)] = book.assert_same(tape.replay(target,fee,rate),tape.bridge(d,fee,rate))
        digest = pd.util.hash_pandas_object(a,index=True).to_numpy().tobytes()
        save(OUT/'ready.json',dict(errors=checks,allocation_hash=hashlib.sha256(digest).hexdigest()))
        print('all arms checked',flush=True)
    else:
        digest = hashlib.sha256(pd.util.hash_pandas_object(a,index=True).to_numpy().tobytes()).hexdigest()
        assert read(OUT/'ready.json')['allocation_hash']==digest
        save(OUT/'allocation.parquet',a)
        save(OUT/'signals.parquet',x.assign(old_long=z.gt(0)&active,active=active).reset_index())
        save(OUT/'lock.json',{p:sha(OUT/p) for p in ('allocation.parquet','signals.parquet')})
        print('committed allocation',digest,flush=True)


def eligible(rows,k):
    tab = {(r['arm'],r['fee'],r['period']):r for r in rows}
    for fee,_ in book.COSTS:
        a,b = tab[k,fee,'all'],tab['BASE',fee,'all']
        if not (a['cagr']>b['cagr'] and a['sharpe']>b['sharpe'] and a['dd']<b['dd']
                and min(tab[k,fee,v]['delta'] for v in ('all','early','2020'))>0):
            return False
    return True


def validation():
    assert all(sha(OUT/k)==v for k,v in read(OUT/'lock.json').items())
    a = pd.read_parquet(OUT/'allocation.parquet')
    w,checks = book.settlement(a)
    save(OUT/'weekly.parquet',w)
    save(OUT/'checks.json',checks)


def report():
    rows = book.compare(pd.read_parquet(OUT/'weekly.parquet'))
    passed = [k for k in CANDIDATES if eligible(rows,k)]
    def priority(k):
        return (k=='DUAL',min(r['delta'] for r in rows if r['arm']==k and r['period']=='all'))
    selected = max(passed,key=priority) if passed else None
    save(OUT/'summary.json',dict(qualified=passed,selected=selected,
         strict=[k for k in CANDIDATES if book.passed(rows,k)],metrics=rows,
         files={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                and p.name not in ('summary.json','jobs.json','manifest.json')}))
    print('qualified',passed,'selected',selected,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,
                dict(preflight=['ready.json'],plan=['allocation.parquet','signals.parquet','lock.json'],
                     validation=['weekly.parquet','checks.json'],report=['summary.json']),
                book.PRODUCERS+['scenario_budget_a001_report'],
                deps=[Path(book.__file__),book.PARENT],protocol=PROTOCOL)
    else:
        {'preflight':lambda:construct(True),'plan':construct,'validation':validation,'report':report}[stage]()
