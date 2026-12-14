"""Cost-aware adverse-leg sizing with two competing estimates and one live target path."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_trial
import run_scenario_budget as scenario
from hybrid_persistent import O, OUT, ROOT, read, save, sha

PARENTS = dict(validation=O/'horizon_mandate_v1/a001',test=O/'horizon_history_v1/a001')
SNAP = O/'dataset_v2/standard_v1/snapshots'
FEATURES = dict(validation=SNAP/'validation/weekly.parquet',test=SNAP/'history/weekly.parquet')
CANDIDATES = ('BOUND',)
ARMS = (*CANDIDATES,'LIMIT','COSTLESS','RISKLESS','EQUAL_EST','MATCH','OLD_CAP')
PROTOCOL = ROOT/'docs/research_20261213_net_hedge_protocol.md'
NEEDS = ['scenario_budget_a001_report','horizon_mandate_a001_report','horizon_history_a001_report']
DEPS = [Path(scenario.__file__),ROOT/'docs/research_20261213_net_hedge_recovery.md',
        ROOT/'docs/evidence/20261213_net_hedge_recovery/a001.json']
GRID = np.arange(26,dtype=float)/100.


def inputs():
    src = O/'scenario_budget_v1/a001'
    files = book.locked(src/'manifest.json',scenario.EXPERT/'fit.json',scenario.CONTEXT,src/'source/run_scenario_budget.py')
    assert sha(Path(scenario.__file__))==sha(src/'source/run_scenario_budget.py')
    files += book.locked(scenario.EXPERT/'manifest.json',*FEATURES.values())
    for root in PARENTS.values():
        files += book.locked(root/'summary.json',root/'allocation.parquet',root/'signals.parquet',root/'weekly.parquet')
        archived = ROOT/'docs/evidence'/('20261213_'+root.parent.name.removesuffix('_v1'))/'summary.json'
        assert sha(archived)==sha(root/'summary.json')
        files.append(archived)
    return files


def fit():
    """Seal parent estimates and constants. The policy has no free parameters."""
    inputs()
    save(OUT/'fit.json',dict(refitted=False,weights=sha(scenario.EXPERT/'fit.json'),
         signals={k:sha(p/'signals.parquet') for k,p in PARENTS.items()},
         grid=GRID.tolist(),risk_penalty=2.,cost=.003))


def risk(phase,r,active):
    original = pd.read_parquet(PARENTS[phase]/'signals.parquet').set_index('date')
    z = book.legacy(active.index,phase)
    assert original.index.equals(active.index) and z.notna().equals(active)
    assert original.old_long.equals(z.gt(0))
    scenario.SNAPSHOT = FEATURES[phase]
    equal = scenario.forecast(r,active.index)
    weighted = scenario.forecast(r.assign(equal=r['tail']),active.index)
    extra = (.12-.0835)*7/365
    np.testing.assert_allclose(equal.edge+extra,original.fast,rtol=0,atol=1e-12,equal_nan=True)
    np.testing.assert_allclose(equal.p_up,weighted.p_up,atol=1e-14,rtol=0)
    state = original[['old_long','trend']].copy()
    state['active'] = active
    state['slow'] = state.trend+.12*7/365
    state['fast_equal'],state['risk_equal'] = equal.edge+extra,equal.risk
    state['fast'],state['risk'] = weighted.edge+extra,weighted.risk
    state['old_sign'] = np.where(z.gt(0),1.,-1.)
    state['p_up'] = weighted.p_up
    state['worst'] = np.minimum(-state.old_sign*state.fast,-state.old_sign*state.slow)
    assert state.loc[active,['fast_equal','fast','risk_equal','risk','worst','slow']].notna().all().all()
    assert state.loc[active,'risk'].ge(0).all()
    return state


def solve(r,state,rule):
    last,trace = {},[]
    grid = GRID[[0,-1]] if rule=='LIMIT' else GRID
    for d,g in r.groupby('date',sort=True):
        row = state.loc[d]
        if not row.active:
            last = {}
            trace.append((d,0.,0.,0.,0.,0.,0.,0.))
            continue
        original = {(s,k):w for s,k,w in g[['side','symbol','tail']].itertuples(index=False,name=None)}
        keys = sorted(original.keys()|last.keys())
        own = np.array([original.get(k,0.) if k[0]==row.old_sign else 0. for k in keys])
        other = np.array([original.get(k,0.) if k[0]!=row.old_sign else 0. for k in keys])
        old = np.array([last.get(k,0.) for k in keys])
        intent = (1-grid[:,None])*own+grid[:,None]*other
        assert np.max(np.abs(intent.sum(1)-1))<1e-12
        turn = np.abs(intent-old).sum(1)
        f = row.fast_equal if rule=='EQUAL_EST' else row.fast
        v = row.risk_equal if rule=='EQUAL_EST' else row.risk
        b = min(-row.old_sign*f,-row.old_sign*row.slow)
        fee = (turn-turn[0])*(0. if rule=='COSTLESS' else .003)
        risk = 2*(0. if rule=='RISKLESS' else v)*grid**2
        value = b*grid-fee-risk
        i = int(value.argmax()) if b>0 else 0
        assert value[i]>=-1e-12 and grid[i]<=.25
        last = {k:w for k,w in zip(keys,intent[i]) if w>0}
        trace.append((d,grid[i],turn[0],turn[i],b*grid[i],fee[i],risk[i],value[i]))
    return pd.DataFrame(trace,columns=['date','hedge','full_turn','turn','adverse_gain','fee','risk','benefit']).set_index('date')


def make(phase,arms):
    r,active = book.roster(phase)
    state = risk(phase,r,active)
    old = state.old_long.astype(float)
    records,orders = state.copy(),[]
    for k in arms:
        if k=='OLD_CAP':
            a = pd.read_parquet(PARENTS[phase]/'allocation.parquet')
            target = a[a.arm=='QUORUM'].set_index('date').long_target
            assert target.index.equals(active.index)
        else:
            if k=='MATCH':
                h = records.BOUND_hedge.where(active).groupby(old).transform('mean').fillna(0.)
                for d in [0.,1.]:
                    mask = active&old.eq(d)
                    assert abs(h[mask].sum()-records.loc[mask,'BOUND_hedge'].sum())<1e-12
            else:
                opt = solve(r,state,k)
                h = opt.hedge
                records = records.join(opt.add_prefix(k+'_'))
            target = old*(1-h)+(1-old)*h
        orders.append(book.decision(k,active,target,'tail'))
    return pd.concat(orders,ignore_index=True),records.reset_index()


def gate(t,k):
    return hybrid_trial.valid(t,k) and all(t[k,f,'all']['bp']>t['MATCH',f,'all']['bp'] and
           t[k,f,'all']['dd']<t['TAIL',f,'all']['dd'] for f,_ in book.COSTS)


def preflight():
    inputs()
    r,active = book.roster('validation')
    orders,trace = make('validation',ARMS)
    opt = trace.set_index('date')
    prefix = active.index[:91]
    test = solve(r[r.date.isin(prefix)],opt.loc[prefix],'BOUND')
    pd.testing.assert_frame_equal(test.add_prefix('BOUND_'),opt.loc[prefix,test.add_prefix('BOUND_').columns],
                                  check_exact=True)
    assert opt.loc[opt.worst<=0,'BOUND_hedge'].eq(0.).all()
    np.testing.assert_allclose(opt.BOUND_benefit,opt.BOUND_adverse_gain-opt.BOUND_fee-opt.BOUND_risk,
                               rtol=0,atol=1e-12)
    previous = {}
    dates = []
    for _,g in book.orders(r,orders[orders.arm=='BOUND']).groupby('date',sort=True):
        new = {(s,k):w for k,s,w in g[['symbol','side','target']].itertuples(index=False,name=None)}
        dates.append(sum(abs(new.get(k,0)-previous.get(k,0)) for k in sorted(new.keys()|previous.keys())))
        previous = new
    np.testing.assert_allclose(dates,opt.BOUND_turn,rtol=0,atol=1e-12)
    parent = pd.read_parquet(PARENTS['validation']/'allocation.parquet')
    pd.testing.assert_frame_equal(orders[orders.arm=='OLD_CAP'].assign(arm='QUORUM').reset_index(drop=True),
       parent.loc[parent.arm=='QUORUM',orders.columns].reset_index(drop=True),check_exact=True)
    save(OUT/'ready.json',dict(same_prior=True,prefix=len(prefix),fee_error=float(abs(np.array(dates)-opt.BOUND_turn).max())))


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])

