"""Conditional insurance for unusually large current-basket downside variation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import downside_budget as budget
import holding_stress as stress
import hybrid_portfolio as book
import hybrid_guard_trial as trial
import hybrid_scenarios as fixed
import run_regret_hedge as parent
from hybrid_persistent import OUT,ROOT,save,sha

PROTOCOL = ROOT/'docs/research_20261213_downside_guard_protocol.md'
REFS, PARENT = parent.REFS, parent.PARENT
CANDIDATES = ('DOWNSIDE','TREND')
ARMS = (*CANDIDATES,'CASH')
PAIRS = [('TREND','DOWNSIDE'),('DOWNSIDE','CASH')]
NEEDS = [*parent.NEEDS,'regret_hedge_a001_report','stress_budget_a001_report']
DEPS = [*parent.DEPS,*(Path(m.__file__) for m in (budget,stress,stress.limits,parent))]


def inputs():
    files = parent.inputs()
    for tag,mod in (('stress_budget',stress),('regret_hedge',parent)):
        entry = Path(mod.__file__)
        fixed_copy = ROOT/'outputs'/(tag+'_v1')/'a001/source'/entry.name
        assert sha(entry)==sha(fixed_copy)
        files.append(fixed_copy)
    return files


def state(phase):
    (original,alternate),active = parent.short.parent.rosters(phase)
    r = parent.basket(original,alternate)
    z = pd.read_parquet(PARENT/f'{phase}_signals.parquet').set_index('date')
    assert z.index.equals(active.index) and z.active.equals(active)
    assert z.old_long.equals(book.legacy(active.index,phase).gt(0))
    assert np.isfinite(z.loc[active,['JOINT_hedge','BOUND_slow']]).all().all()
    return r,z[['active','old_long','JOINT_hedge','BOUND_slow']]


def decide(r,z,prices,arms):
    sc = stress.Scenarios(prices)
    out = []
    for date,g in r.groupby('date',sort=True):
        row = z.loc[date]
        if not row.active:
            continue
        side = 1 if row.old_long else -1
        a,ma,e = sc.stress(date,g[g.side==side],'tail')
        b,mb,f = sc.stress(date,g[g.side==-side],'tail')
        assert e==f and sc.calendar[e-1]<=date
        rule = budget.protect(a[:,0],b[:,0],row.JOINT_hedge)
        signed = side*row.BOUND_slow
        for arm in arms:
            split = budget.allocate(rule,signed<0.,arm)
            out.append(dict(date=date,through=sc.calendar[e-1],arm=arm,side=side,slow_signed=signed,
                            impute_all_horizons=(ma+mb)/2.,**rule,**split))
    q = pd.DataFrame(out)
    assert len(q)==z.active.sum()*len(arms) and not q.duplicated(['arm','date']).any()
    assert q.cash.ge(-1.e-12).all() and q.after.le(q.before+1.e-13).all()
    return q


def design(phase,arms):
    r,z = state(phase)
    prices = stress.close_panel(z.index[0],z.index[-1])
    choices = decide(r,z,prices,arms)
    mid = z.index[len(z)//2]
    control = decide(r[r.date<=mid],z.loc[:mid],prices.loc[:mid],arms)
    pd.testing.assert_frame_equal(control,choices[choices.date<=mid],check_exact=True)
    a = pd.read_parquet(PARENT/f'{phase}_allocation.parquet')
    orders = pd.read_parquet(PARENT/f'{phase}_intents.parquet')
    joint = a[a.arm=='JOINT'].set_index('date')
    assert joint.index.equals(z.index)
    floor = np.where(z.old_long,joint.short_target,joint.long_target)
    np.testing.assert_allclose(floor,z.JOINT_hedge,atol=1.e-12,rtol=0)
    expected = orders[orders.arm.eq('JOINT')].drop(columns='arm')
    check = book.orders(r,joint.reset_index())
    sort = lambda p:p.sort_values(book.KEY+['side']).reset_index(drop=True)
    pd.testing.assert_frame_equal(sort(check),sort(expected),check_dtype=False,
                                  check_exact=False,atol=1.e-12,rtol=0)
    alloc = [a[a.arm.isin(REFS)]]
    intents = [orders[orders.arm.isin(REFS)]]
    for arm in arms:
        q = choices[choices.arm==arm].set_index('date')
        own = q[['main','other']]
        ref = own.groupby(q.side).transform('mean')
        np.testing.assert_allclose(own.groupby(q.side).sum(),ref.groupby(q.side).sum(),atol=1.e-12,rtol=0)
        for name,split in ((arm,own),('MATCH_'+arm,ref)):
            both = split.reindex(z.index,fill_value=0.)
            buy = np.where(z.old_long,both.main,both.other)
            sell = np.where(z.old_long,both.other,both.main)
            frame = pd.DataFrame(dict(arm=name,date=z.index,kind='tail',long_target=buy,short_target=sell))
            alloc.append(frame)
            intents.append(book.orders(r,frame).assign(arm=name))
    allocation = pd.concat(alloc,ignore_index=True)
    assert allocation.groupby('arm').size().eq(len(z)).all()
    return dict(allocation=allocation,intents=pd.concat(intents,ignore_index=True),scenarios=choices)


def diagnose(arms,frames,w):
    results = {}
    for arm,frame in frames['scenarios'].groupby('arm'):
        extra = frame.extra>1.e-12
        result = dict(n=len(frame),breach=int(frame.breach.sum()),adverse=int((frame.slow_signed<0).sum()),
                      additional=int(extra.sum()),infeasible=int((~frame.feasible).sum()),
                      mean_extra=float(frame.extra.mean()),mean_cash=float(frame.cash.mean()))
        for f,_ in book.COSTS:
            returns = w[w.fee==f].pivot(index='date',columns='arm',values='net')
            inc = (returns[arm]-returns.JOINT)*1.e4
            result[str(f)] = dict(vs_joint=float(inc.mean()),on_change_bp=float(inc[frame.date[extra]].sum()),
                                  other_bp=float(inc[~inc.index.isin(frame.date[extra])].sum()))
        results[arm] = result
    return results


def preflight():
    inputs()
    test = np.r_[np.zeros(252),np.full(20,.12)]
    assert budget.protect(test,-test,.05)['hedge']==.25
    assert budget.protect(test,2*test,.05)['hedge']==.05
    r,z = state('validation')
    start,mid,end = z.index[[0,33,49]]
    panel = stress.close_panel(start,end)
    before = stress.close_panel(start,mid)
    pd.testing.assert_frame_equal(before,panel.loc[:mid,before.columns],check_exact=True)
    args = (r[r.date<=mid],z.loc[:mid])
    a = decide(*args,before,ARMS)
    panel.loc[panel.index>mid] *= 13
    b = decide(*args,panel,ARMS)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    save(OUT/'ready.json',dict(prefix=len(a),path_tests=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
