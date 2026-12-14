"""Counterfactual costs of two estimates, with and without a legacy direction constraint."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import relative_allocation as relative
import run_short_disagreement as short
from hybrid_persistent import ROOT,O,OUT,save,read,sha

PROTOCOL = ROOT/'docs/research_20261213_regret_hedge_protocol.md'
PARENT = O/'joint_budget_v1/a001'
REFS = dict(trial.REFS,JOINT=PARENT,BUDGET=PARENT)
CANDIDATES = ('REGRET','REGRET_B','FREE')
ARMS = (*CANDIDATES,'MEAN_B')
PAIRS = [('REGRET_B','REGRET'),('REGRET_B','MEAN_B'),('FREE','REGRET_B')]
NEEDS = ['joint_budget_a001_report','short_disagreement_a001_report']
DEPS = [Path(m.__file__) for m in (relative,short)]


def inputs():
    files = fixed.parent(PARENT,'joint_budget',['weekly','signals','allocation','intents'])+short.inputs()
    assert sha(Path(short.__file__))==sha(PARENT/'source'/Path(short.__file__).name)
    files += book.locked(PARENT/'manifest.json',PARENT/'source'/Path(short.__file__).name)
    assert 'JOINT' in read(PARENT/'summary.json')['passed']
    return files


def basket(original,alternate):
    long = original.loc[original.side.eq(1),['date','symbol','side','equal','tail']]
    def items(frame):
        return frame[frame.side==-1].groupby('date').symbol.agg(tuple).to_dict()
    a,b = items(original),items(alternate)
    assert set(a)==set(b)
    rows = []
    for d in sorted(a):
        allocation,_,_ = short.union(a[d],b[d])
        rows.extend((d,name,-1,w[3],w[3]) for name,w in allocation.items())
    r = pd.concat([long,pd.DataFrame(rows,columns=long.columns)],ignore_index=True)
    r = r.sort_values(['date','side','symbol']).reset_index(drop=True)
    assert not r.duplicated(book.KEY+['side']).any()
    return r


def independent(data,arm):
    # Only the two estimates, variance, unit baskets and the active clock enter FREE.
    legs,state = data
    return relative.walk(legs,state)


def decisions(r,x,k,side):
    original = k=='REGRET'
    pair = x[['BOUND_fast' if original else 'fast','BOUND_slow','BOUND_risk' if original else 'risk']]
    state = pair.to_numpy()
    books = [{(s,u):w for s,u,w in q[['side','symbol','tail']].itertuples(index=False,name=None)} if valid else {}
             for (d,q),valid in zip(r.groupby('date',sort=True),x.active)]
    assert list(r.date.unique())==list(x.index)
    def predict(z):
        if k=='FREE':
            return independent((books,state),k)
        return relative.walk(books,state,z,'mean' if k=='MEAN_B' else 'regret')
    rows = predict(side)
    if k=='FREE':
        assert rows==predict(~side)
    cap = len(rows)//2
    prefix = relative.walk(books[:cap],state[:cap],None if k=='FREE' else side[:cap],
                           'mean' if k=='MEAN_B' else 'regret')
    assert prefix==rows[:cap]
    return pd.DataFrame(rows,index=x.index)


def design(phase,arms):
    (original,alternate),active = short.parent.rosters(phase)
    r = basket(original,alternate)
    x = pd.read_parquet(PARENT/f'{phase}_signals.parquet').set_index('date')
    assert x.index.equals(active.index) and x.active.equals(active)
    old = x.old_long.to_numpy()
    assert np.array_equal(old,book.legacy(active.index,phase).gt(0))
    baseline = pd.read_parquet(PARENT/f'{phase}_allocation.parquet')
    prior = pd.read_parquet(PARENT/f'{phase}_intents.parquet')
    a = [baseline[baseline.arm.isin(REFS)]]
    plans = []
    for arm in arms:
        view = r if arm!='REGRET' else original
        q = decisions(view,x,arm,old)
        grouping = pd.Series(0 if arm=='FREE' else old,index=active.index)
        h = q.share
        match = h.where(active).groupby(grouping).transform('mean').fillna(0.)
        np.testing.assert_allclose(h[active].groupby(grouping).mean(),
                                   match[active].groupby(grouping).mean(),rtol=0,atol=1.e-12)
        if arm!='FREE':
            assert ((h[active]-x.old_long[active].astype(float)).abs()<=.25+1.e-12).all()
        plans.append(q.assign(arm=arm,active=active,reference=match).rename_axis('date').reset_index())
        for name,share in [(arm,h),('MATCH_'+arm,match)]:
            a.append(book.decision(name,active,share,'tail'))
    all_targets = pd.concat(a,ignore_index=True)
    positions = []
    for k,order in all_targets.groupby('arm',sort=False):
        basic = k in ('BASE','TAIL','BOUND','REGRET','MATCH_REGRET')
        f = book.orders(original if basic else r,order)
        if k in REFS:
            ref = prior.loc[prior.arm.eq(k),f.columns]
            key = book.KEY+['side']
            pd.testing.assert_frame_equal(f.sort_values(key).reset_index(drop=True),ref.sort_values(key).reset_index(drop=True),
                                          check_dtype=False,atol=1.e-12,rtol=0,check_exact=False)
        positions.append(f.assign(arm=k))
    return dict(allocation=all_targets,intents=pd.concat(positions,ignore_index=True),
                scenarios=pd.concat(plans,ignore_index=True))


def diagnose(arms,frames,w):
    result = {}
    for k,p in frames['scenarios'].groupby('arm'):
        p = p[p.active]
        oppose = np.sign(p.fast)!=np.sign(p.slow)
        if k!='MEAN_B':
            assert (p.regret<=p.initial+1.e-12).all()
        result[k] = dict(long=float(p.share.mean()),split=int(p.share.between(0.,1.,inclusive='neither').sum()),
                         conflict=int(oppose.sum()),traded=int((p.anchor!=p.share).sum()),
                         split_conflict=int((oppose&(p.anchor!=p.share)).sum()),
                         cost=float(p.fee.mean()),regret=float(p.regret.mean()),before=float(p.initial.mean()))
    return result


def preflight():
    inputs()
    j,stats = relative.select(.02,-.02,0.,.5,np.arange(101)/100.,np.ones(101))
    assert j==50 and abs(stats['regret']-.01)<1.e-12
    _,stats = relative.select(-.02,-.01,0.,1.,np.arange(75,101)/100.,np.ones(26))
    assert stats['share']==.75 and stats['regret']==0.
    save(OUT/'ready.json',dict(symmetric=True,paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
