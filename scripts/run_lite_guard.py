"""Recompute protection on P6 alone. No T2 or previous hedge is supplied to the policy."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import holding_stress as risk
import hybrid_guard_trial as trial
import root_six as six
import root_slim as root
import root_guard_inputs as parent
from hybrid_persistent import ROOT,O,OUT,read,save,sha

book = trial.book
PROTOCOL = ROOT/'docs/research_20261214_lite_guard_protocol.md'
KIT = O/'root_kit_v1/a001'
PLAIN = O/'plain_guard_v1/a001'
ARMS = ('PLAIN6',)
PAIRS = []
REFS = dict.fromkeys(('BASE','TAIL','ROOT','SPLIT'),PLAIN)
NEEDS = ['plain_guard_a001_report','root_kit_a001_report','sleeve_attribution_a001_report']
DEPS = [Path(m.__file__) for m in (root,six,risk,risk.limits)]+parent.DEPS


def inputs():
    sources = parent.signed('root_kit',KIT,[p+'.npz' for p in parent.PHASES])
    sources += parent.signed('plain_guard',PLAIN,[f'{p}_{k}.parquet' for p in parent.PHASES
                                      for k in ('allocation','intents','scenarios','weekly')])
    sources += book.locked(PLAIN/'manifest.json',risk.marks.CAL,risk.marks.RAW,risk.marks.HFQ)
    for s in root.SEEDS:
        name = KIT/'weights'/f's{s}.json'
        assert sha(name)==read(KIT/'summary.json')['files'][str(name.relative_to(KIT))]==root.WEIGHTS[s]
        sources.append(name)
    for mod in (risk,risk.limits):
        path = Path(mod.__file__)
        frozen = PLAIN/'source'/path.name
        if frozen.exists():
            assert sha(path)==sha(frozen)
            sources.append(frozen)
    return sources+[ROOT/f'docs/research_20261214_{k}_results.md' for k in
                    ('sleeve_attribution','plain_guard','root_kit')]


def losses(panel,market):
    d = pd.Timestamp(market['date'])
    px = panel.loc[:d].tail(282)
    if len(px)!=282 or not px.index.is_monotonic_increasing or not px.index.is_unique:
        raise ValueError('need 282 past sessions')
    move = (px/px.shift()-1.).iloc[10:]
    if move.notna().sum(axis=1).min()<100:
        raise ValueError('sparse prices')
    sessions = move.index.strftime('%Y-%m-%d').tolist()
    values = move.to_numpy(float)
    r = np.where(np.isfinite(values),values,np.nanmedian(values,axis=1,keepdims=True))
    assert np.isfinite(r).all()
    long = market['b0']
    p6 = market['p6']
    i,j = (move.columns.get_indexer(list(names)) for names in (long,p6))
    assert min(i)>=0 and min(j)>=0
    buy = (-r[:,i])@np.array(list(long.values()))
    sell = r[:,j].mean(1)
    return dict(date=market['date'],through=sessions[-1],sessions=sessions,long=buy.tolist(),short=sell.tolist())


def build(phase,check=False):
    assert phase in parent.PHASES
    path = KIT/f'{phase}.npz'
    assert read(KIT/'summary.json')['files'][path.name]==sha(path)
    with np.load(path,allow_pickle=False) as f:
        rows = json.loads(f['observations'].tobytes())
        features = {s:f[f'x{s}'] for s in root.SEEDS}
    active = [pd.Timestamp(q['market']['date']) for q in rows if q['market']['active']]
    prices = risk.close_panel(active[0],active[-1])
    models = root.weights(KIT/'weights')
    assert len(rows)==parent.PHASES[phase]
    j = 0
    for row in rows:
        m = row['market']
        if not m['active']:
            continue
        now = {k:m[k] for k in ('date','active','trend','b0','p6')}
        shock = losses(prices,now)
        x = dict(symbols=row['features']['symbols'])
        x.update({f'x{s}':z[j].tolist() for s,z in features.items()})
        request = dict(version='six/1',market=now,features=x,shock=shock)
        result = six.step(request,models)
        d = pd.Timestamp(now['date'])
        if check and j in (0,23,len(active)-1):
            assert shock==losses(prices.loc[:d].copy(),now)
            try:
                six.step(dict(request,market=dict(now,t2=now['p6'])),models)
            except ValueError:
                pass
            else:
                raise AssertionError('alternative roster accepted')
        # Reference losses are read for comparison only, after this independent decision.
        old = row['shock']
        assert old['through']==shock['through'] and old['sessions']==shock['sessions']
        err,changed = (float(abs(np.array(shock[k])-old[k]).max()) for k in ('long','short'))
        assert err<1.e-12
        f = result['facts']
        yield dict(arm='PLAIN6',date=d,through=f['through'],main_long=result['decision']['main_long'],
            score=result['decision']['score'],hedge=f['protect']['PLAIN6'],long_error=err,short_change=changed,
            d5=f['five']['observed'],d20=f['twenty']['observed'],loss=f['loss'],cap=f['budget'],
            slow_signed=f['slow_signed']),result['targets']['PLAIN6']
        j += 1
    assert all(len(v)==j for v in features.values())


def preflight():
    inputs()
    z = [row for row,_ in build('validation',True)]
    assert len(z)==140 and all(row['through']<=row['date'].date().isoformat() for row in z)
    save(OUT/'ready.json',dict(active=len(z),causal=True,no_alt=True,long_error=max(r['long_error'] for r in z)))


def design(phase,arms):
    assert tuple(arms)==ARMS
    facts,expected = zip(*build(phase))
    plan = pd.DataFrame(facts).set_index('date')
    roster,active = book.roster(phase)
    assert plan.index.equals(active[active].index)
    # Controls enter only after the new path has been determined.
    def reference(label):
        return pd.read_parquet(PLAIN/f'{phase}_{label}.parquet',filters=[('arm','in',list(REFS))])
    a,w = [reference(k) for k in ('allocation','intents')]
    prev = pd.read_parquet(PLAIN/f'{phase}_scenarios.parquet',filters=[('arm','=','SPLIT')]).set_index('date')
    assert prev.index.equals(plan.index)
    np.testing.assert_array_equal(plan.main_long,prev.main_long)
    np.testing.assert_allclose(plan.score,prev.score,rtol=0.,atol=1.e-10)
    plan['prior'] = prev.hedge
    dem = plan.main_long
    matched = plan.hedge.groupby(dem).transform('mean')
    np.testing.assert_allclose(matched.groupby(dem).sum(),plan.hedge.groupby(dem).sum(),rtol=0.,atol=1.e-12)
    allocs,orders = [a],[w]
    for k,h in [('PLAIN6',plan.hedge),('MATCH_PLAIN6',matched)]:
        portion = h.where(~dem,1.-h).reindex(active.index,fill_value=0.)
        schedule = book.decision(k,active,portion,'tail')
        q = book.orders(roster,schedule)
        q = q[q.target.gt(0.)].copy()
        if k=='PLAIN6':
            oracle = {(d,r['side'],r['symbol']):r['weight'] for d,entries in zip(plan.index,expected,strict=True) for r in entries}
            actual = {(r.date,r.side,r.symbol):r.target for r in q.itertuples()}
            assert len(actual)==len(q) and oracle.keys()==actual.keys()
            assert max(abs(v-oracle[k]) for k,v in actual.items())<1.e-12
        allocs.append(schedule)
        orders.append(q.assign(arm=k))
    return dict(scenarios=plan.reset_index(),allocation=pd.concat(allocs,ignore_index=True),
                intents=pd.concat(orders,ignore_index=True))


def diagnose(arms,frames,ledger):
    z = frames['scenarios']
    assert set(arms)=={'PLAIN6'}
    delta = abs(z.hedge-z.prior)
    proof = dict(active=len(z),long_error=float(z.long_error.max()),changed_losses=int(z.short_change.gt(1.e-12).sum()),
                 new_count=int(z.hedge.gt(0.).sum()),old_count=int(z.prior.gt(0.).sum()),
                 changed_protection=int(delta.gt(1.e-12).sum()),largest_change=float(delta.max()))
    for f,_ in book.COSTS:
        q = ledger[ledger.fee.eq(f)]
        sub = q.groupby('arm')[['net','turnover','trading_cost','borrow_cost']].mean()
        proof[str(f)] = (sub.loc['PLAIN6']-sub.loc['SPLIT']).to_dict()
    return proof


if __name__=='__main__':
    trial.run(sys.modules[__name__])
