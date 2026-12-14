"""Factor out daily consensus protection and the full opposite-basket grid."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import exposure_control as control
import hybrid_portfolio as book
import hybrid_guard_trial as trial
import hybrid_scenarios as fixed
import run_downside_guard as guard
from hybrid_persistent import ROOT,O,OUT,save,sha

PROTOCOL = ROOT/'docs/research_20261213_net_exposure_protocol.md'
PARENT = O/'downside_guard_v1/a001'
REFS = {k:PARENT for k in [*guard.REFS,'TREND']}
ARMS = ('NET','CLEAN','SCALED')
PAIRS = [('NET','CLEAN'),('NET','SCALED'),('CLEAN','SCALED')]
NEEDS = [*guard.NEEDS,'downside_guard_a001_report']
DEPS = [*guard.DEPS,Path(guard.__file__),Path(control.__file__)]


def inputs():
    files = guard.inputs()+fixed.parent(PARENT,'downside_guard',['allocation','intents','weekly','scenarios'])
    for mod in (guard,guard.budget,guard.stress):
        src = Path(mod.__file__)
        frozen = PARENT/'source'/src.name
        assert sha(src)==sha(frozen)
        files.extend(book.locked(PARENT/'manifest.json',frozen))
    return files


def signals(r,z,prices,arms):
    sc = guard.stress.Scenarios(prices)
    rows = []
    for date,g in r.groupby('date',sort=True):
        v = z.loc[date]
        if not v.active:
            continue
        side = 1 if v.old_long else -1
        a,_,e = sc.stress(date,g[g.side==side],'tail')
        b,_,f = sc.stress(date,g[g.side==-side],'tail')
        assert e==f and sc.calendar[e-1]<=date
        signed = v.BOUND_slow*side
        for k in arms:
            h = None if k in ('NET','CLEAN') else v.JOINT_hedge
            q = control.proposal(a[:,0],b[:,0],signed,k,h)
            assert 0.<=q['floor']<=q['hedge']<=.25
            rows.append(dict(date=date,arm=k,through=sc.calendar[e-1],side=side,slow_signed=signed,**q))
    out = pd.DataFrame(rows)
    assert not out.duplicated(['date','arm']).any() and len(out)==len(arms)*z.active.sum()
    return out


def design(phase,arms):
    r,z = guard.state(phase)
    prices = guard.stress.close_panel(z.index[0],z.index[-1])
    z1 = signals(r,z,prices,[*arms,'TREND'])
    simple = [k for k in arms if k in ('NET','CLEAN')]
    if simple:
        unrelated = z.assign(JOINT_hedge=np.nan)
        independent = signals(r,unrelated,prices,simple)
        pd.testing.assert_frame_equal(independent,z1[z1.arm.isin(simple)].reset_index(drop=True),check_exact=True)
    base = pd.read_parquet(PARENT/f'{phase}_allocation.parquet')
    prior = pd.read_parquet(PARENT/f'{phase}_intents.parquet')
    original = pd.read_parquet(PARENT/f'{phase}_scenarios.parquet')
    old = original[original.arm.eq('TREND')].set_index('date')
    new = z1[z1.arm.eq('TREND')].set_index('date')
    assert new.index.equals(old.index)
    np.testing.assert_allclose(new.hedge,old.other,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(new[['before','limit']],old[['before','limit']],atol=1.e-12,rtol=0)
    alloc = [base[base.arm.isin(REFS)]]
    intents = [prior[prior.arm.isin(REFS)]]
    for k in arms:
        q = z1[z1.arm.eq(k)].set_index('date')
        match = q.hedge.groupby(q.side).transform('mean')
        np.testing.assert_allclose(match.groupby(q.side).mean(),q.hedge.groupby(q.side).mean(),rtol=0,atol=1e-12)
        for name,h in ((k,q.hedge),('MATCH_'+k,match)):
            share = h.where(q.side<0.,1.-h).reindex(z.index,fill_value=0.)
            plan = book.decision(name,z.active,share,'tail')
            alloc.append(plan)
            intents.append(book.orders(r,plan).assign(arm=name))
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(intents,ignore_index=True),
                scenarios=z1)


def diagnose(arms,frames,w):
    result = {}
    for k,q in frames['scenarios'].groupby('arm'):
        active = q.hedge>q.floor+1.e-12
        result[k] = dict(traded=len(q),trigger=int(q.trigger.sum()),extra=int(active.sum()),
            max_hedge=int(q.hedge.eq(.25).sum()),any_hedge=int(q.hedge.gt(0.).sum()),
            mean=float(q.hedge.mean()),over=int((active&(q.actual>q.limit+1.e-12)).sum()),
            riskier=int((active&(q.actual>q.before+1.e-12)).sum()))
        for f,_ in book.COSTS:
            gains = w[w.fee.eq(f)].pivot(index='date',columns='arm',values='net')
            result[k][str(f)] = {ref:float((gains[k]-gains[ref]).mean()*1e4) for ref in ('BUDGET','JOINT','TREND')}
    return result


def preflight():
    inputs()
    assert control.scale(0.,.02,.015,True)==.125
    assert control.scale(.1,.01,.005,True)==.25
    assert control.scale(.0,.02,.015,False)==0.
    r,z = guard.state('validation')
    start,mid,end = z.index[[0,31,40]]
    panel = guard.stress.close_panel(start,end)
    args = r[r.date<=mid],z.loc[:mid]
    prior = signals(*args,panel.loc[:mid],ARMS)
    panel.loc[panel.index>mid] *= 10.
    pd.testing.assert_frame_equal(prior,signals(*args,panel,ARMS),check_exact=True)
    save(OUT/'ready.json',dict(prefix=len(prior),path_tests=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
