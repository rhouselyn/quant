"""Independent temporary-hedge decisions from visible training analogues."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import analogue_allocation as local
import hybrid_portfolio as book
import hybrid_trial
import return_protection as robust
import run_direct_policy as pair
from hybrid_persistent import O, OUT, ROOT, read, save, sha

PROTOCOL = ROOT/'docs/research_20261213_return_guard_protocol.md'
PREV = O/'analogue_policy_v1/a001'
CANDIDATES = ('ROUND','CASH')
ARMS = (*CANDIDATES,'ONLY_COST','ONLY_YEAR','VISIBLE','LONG','MATCH_ROUND','MATCH_CASH')
NEEDS = [*pair.NEEDS,'analogue_policy_a001_report']
PACKAGES = ('scipy',)
DEPS = [Path(v.__file__) for v in (local,robust,pair,pair.lp)]


def inputs():
    archive = ROOT/'docs/evidence/20261213_analogue_policy'
    assert sha(PREV/'summary.json')==sha(archive/'summary.json')==read(archive/'archive.json')['summary.json']
    files = book.locked(PREV/'summary.json',PREV/'fit.json',PREV/'memory.parquet',PREV/'validation_allocation.parquet')
    for script in (local,pair):
        path = Path(script.__file__)
        frozen = PREV/'source'/path.name
        assert sha(frozen)==sha(path)
        files.extend(book.locked(PREV/'manifest.json',frozen))
    return files+pair.inputs()+[archive/'archive.json',archive/'summary.json']


def memory():
    log = read(PREV/'fit.json')
    assert log['inputs']['memory.parquet']==sha(PREV/'memory.parquet')
    table = pd.read_parquet(PREV/'memory.parquet').set_index('date')
    assert table.index.is_unique and table.index.is_monotonic_increasing
    assert len(table)==355 and set(table.index.year)==set(range(2011,2018))
    assert pd.Timestamp(log['clock']['latest'])<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    return table[log['channels']],table[['long','short']].to_numpy()


def fit():
    x,y = memory()
    save(OUT/'fit.json',dict(training=len(x),last=str(x.index[-1].date()),readout='public_only',
         slots=52,memory=sha(PREV/'memory.parquet'),cost=.003,columns=list(x.columns)))


def make(phase,arms):
    x,y = memory()
    fit = read(OUT/'fit.json')
    assert sha(PREV/'memory.parquet')==fit['memory']
    r,active = book.roster(phase)
    days = active.index[active]
    z = pair.features(phase,r[book.KEY+['side']],days)
    assert x.columns.equals(z.columns)
    distances = local.distances(x,z,[9,4,4])
    mass = np.stack([local.kernel(d) for d in distances])
    baskets = {d:{(s,k):w for s,k,w in q[['side','symbol','tail']].itertuples(index=False,name=None)}
               for d,q in r.groupby('date',sort=True)}
    traces,plans = z.copy(),[]
    selected = {}
    for k in arms:
        cash = k in ('CASH','MATCH_CASH')
        if k=='LONG':
            h = pd.Series(0.,index=days)
        elif k.startswith('MATCH_'):
            prior = selected[k.removeprefix('MATCH_')]
            h = pd.Series(prior.mean(),index=days)
            assert abs(h.sum()-prior.sum())<1.e-12
        else:
            before,stats = {},[]
            for d in active.index:
                if not active[d]:
                    before = {}
                    continue
                w = mass[len(stats)]
                legs = baskets[d]
                if k=='VISIBLE':
                    before,raw = local.decide(legs,before,y,w)
                    result = dict(protection=1.-raw['share'],estimated_turn=raw['turn'])
                else:
                    before,result = robust.value(legs,before,y,w,x.index.year,cash=cash,
                        allowance=k!='ONLY_YEAR',sensitive=k!='ONLY_COST')
                stats.append(result)
            frame = pd.DataFrame(stats,index=days)
            h = frame.protection
            selected[k] = h
            traces = traces.join(frame.add_prefix(k+'_'))
        protected = h.reindex(active.index,fill_value=0.)
        plan = book.decision(k,active,1. if cash else 1.-protected,'tail',1.-protected if cash else 1.)
        if k=='VISIBLE':
            assert phase=='validation'
            prior = pd.read_parquet(PREV/'validation_allocation.parquet')
            pd.testing.assert_frame_equal(plan,prior[prior.arm==k].reset_index(drop=True),
                                          check_exact=False,atol=1e-14,rtol=0)
        plans.append(plan)
    return pd.concat(plans,ignore_index=True),traces.reindex(active.index).rename_axis('date').reset_index()


def gate(table,k):
    return hybrid_trial.valid(table,k) and all(
        table[k,f,'all']['bp']>table['MATCH_'+k,f,'all']['bp'] for f,_ in book.COSTS)


def preflight():
    inputs()
    rng = np.random.default_rng(24)
    for trial in range(100):
        l,r,s = rng.dirichlet(np.ones(10),size=3)
        x = float(rng.uniform())
        before = np.abs(l-r).sum()
        now = np.abs(l*(1-x)-r).sum()
        assert now-before<=x+1.e-12 and now+x*s.sum()-before<=2*x+1.e-12
    x,_ = memory()
    a = x.iloc[:10].copy()
    b = local.distances(x,a,[9,4,4])
    a.iloc[7:,:] += 3.0
    np.testing.assert_array_equal(local.distances(x,a,[9,4,4])[:7],b[:7])
    save(OUT/'ready.json',dict(future_perturbation=3,triangle=100))


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])
