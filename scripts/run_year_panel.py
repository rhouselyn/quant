"""Independent, year-balanced conditional scenarios. Validate annual stability before history."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import annual_scenarios as model
import hybrid_portfolio as book
import hybrid_guard_trial as trial
import hybrid_scenarios as fixed
import run_return_guard as old
from hybrid_persistent import ROOT,O,OUT,save,sha,read

PROTOCOL = ROOT/'docs/research_20261213_year_panel_protocol.md'
PREV = O/'return_guard_v1/a001'
ARMS = ('PANEL','CONSENSUS','AVERAGE','POOL','ONLY_YEAR')
CANDIDATES = ('PANEL','CONSENSUS')
PAIRS = [('PANEL','AVERAGE'),('PANEL','POOL'),('CONSENSUS','PANEL'),
         ('CONSENSUS','POOL'),('PANEL','ONLY_YEAR'),('CONSENSUS','ONLY_YEAR')]
PACKAGES = old.PACKAGES
NEEDS = [*old.NEEDS,'return_guard_a001_report']
DEPS = [*old.DEPS,Path(old.__file__),Path(old.hybrid_trial.__file__),Path(model.__file__)]


def inputs():
    archive = ROOT/'docs/evidence/20261213_return_guard'
    assert sha(PREV/'summary.json')==sha(archive/'summary.json')==read(archive/'archive.json')['summary.json']
    files = book.locked(PREV/'summary.json',PREV/'validation_allocation.parquet',PREV/'validation_weekly.parquet')
    for m in (old,old.robust,old.local):
        entry = Path(m.__file__)
        frozen = PREV/'source'/entry.name
        assert sha(frozen)==sha(entry)
        files += book.locked(PREV/'manifest.json',frozen)
    return files+old.inputs()+[archive/'summary.json',archive/'archive.json']


def predict(training,outcomes,state,positions,arms):
    # No legacy direction, test returns, or validation targets available here.
    assert training.columns.equals(state.columns) and len(positions)==len(state)
    assert training.index.max()<state.index.min()
    dates = list(state.index)
    d = old.local.distances(training,state,[9,4,4])
    last = {k:{} for k in arms}
    records = []
    for j,(date,legs) in enumerate(zip(dates,positions)):
        if j and date<=dates[j-1]:
            raise ValueError('non-monotonic input')
        memory = model.panel(d[j],training.index.year)
        pooled = memory[-1].sum(0)
        for k in arms:
            if k=='ONLY_YEAR':
                last[k],info = old.robust.value(legs,last[k],outcomes,pooled,training.index.year,
                                                cash=False,allowance=False,sensitive=True)
                info = dict(protection=info['protection'],estimated_turn=info['estimated_turn'],
                            objective=info['value'],short_value=info['full_value'])
            else:
                last[k],info = model.decide(legs,last[k],outcomes,memory,k)
            records.append(dict(arm=k,date=date,**info))
    return pd.DataFrame(records)


def design(phase,arms):
    x,y = old.memory()
    r,active = book.roster(phase)
    days = active.index[active]
    assert all(active.iloc[-len(days):]) and int(active.sum())==len(days)
    features = old.pair.features(phase,r[book.KEY+['side']],days)
    baskets = [{(s,k):w for s,k,w in v[['side','symbol','tail']].itertuples(index=False,name=None)}
               for d,v in r.groupby('date',sort=True) if active.at[d]]
    z = predict(x,y,features,baskets,arms)
    early = min(14,len(baskets))
    check = predict(x,y,features.iloc[:early],baskets[:early],arms)
    pd.testing.assert_frame_equal(z.iloc[:len(check)],check,check_exact=True)
    # The controls and the ex post match are formed only after all predictions.
    plans = [fixed.controls(phase)[0]]
    for k in arms:
        h = z[z.arm.eq(k)].set_index('date').protection
        assert h.index.equals(days) and h.between(0.,1.).all()
        target = book.decision(k,active,1.-h.reindex(active.index,fill_value=0.),'tail')
        if k=='ONLY_YEAR':
            assert phase=='validation'
            prior = pd.read_parquet(PREV/'validation_allocation.parquet')
            pd.testing.assert_frame_equal(target,prior[prior.arm==k].reset_index(drop=True),check_exact=True)
        plans.append(target)
        peer = book.decision('MATCH_'+k,active,1.-h.mean(),'tail')
        np.testing.assert_allclose(peer.short_target.sum(),target.short_target.sum(),atol=1.e-12,rtol=0)
        plans.append(peer)
    all_targets = pd.concat(plans,ignore_index=True)
    orders = [book.orders(r,g).assign(arm=k) for k,g in all_targets.groupby('arm',sort=False)]
    return dict(allocation=all_targets,intents=pd.concat(orders,ignore_index=True),scenarios=z)


def diagnose(arms,frames,w):
    results = {}
    for k,v in frames['scenarios'].groupby('arm'):
        out = dict(n=len(v),partial_or_full=int((v.protection>0).sum()),full=int((v.protection==1.).sum()),
                   mean_short=float(v.protection.mean()),estimated_turn=float(v.estimated_turn.mean()))
        if k=='ONLY_YEAR':
            prior = pd.read_parquet(PREV/'validation_weekly.parquet')
            for fee,_ in book.COSTS:
                pick = lambda frame:frame[frame.arm.eq(k)&frame.fee.eq(fee)]
                out[str(fee)] = book.assert_same(pick(w),pick(prior))
        else:
            out['max_pool_share'] = float(v.max_pool_mass.max())
            out['both_positive'] = int(((v.pool_worst>0)&(v.panel_worst>0)).sum())
        results[k] = out
    return results


def preflight():
    inputs()
    x,y = old.memory()
    state = x.iloc[:9].copy()
    state.index = pd.date_range('2018-01-05',periods=9,freq='W-FRI')
    legs = [{(1,'a'):1.,(-1,'b'):1.} for _ in range(9)]
    before = predict(x,y,state,legs,ARMS)
    state.iloc[5:,:] += 5
    after = predict(x,y,state,legs,ARMS)
    pd.testing.assert_frame_equal(before.iloc[:25],after.iloc[:25],check_exact=True)
    years,weights,pooled = model.panel(np.linspace(.1,2.,len(x)),x.index.year)
    assert list(years)==list(range(2011,2018))
    np.testing.assert_allclose(weights.sum(1),1.,atol=1.e-12,rtol=0)
    assert abs(1./np.square(weights.mean(0)).sum()-52)<1.e-6
    vals = np.random.default_rng(410).normal(size=(7,len(x)))
    stats,_,a,b = model.evaluate(vals,weights,pooled)
    for i,year in enumerate(years):
        keep = x.index.year!=year
        for mass,result in [(weights,a),(pooled,b)]:
            np.testing.assert_allclose(result[:,i],np.average(vals[:,keep],axis=1,weights=mass[:,keep].sum(0)),
                                       atol=1.e-11,rtol=0)
    save(OUT/'ready.json',dict(training=len(x),end=str(x.index[-1]),year_sizes=x.groupby(x.index.year).size().to_dict(),
         balanced_ess=52,annual_ess=52/7,columns=list(x.columns),memory=sha(old.PREV/'memory.parquet'),
         perturbed=4,path_tests=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
