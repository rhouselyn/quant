"""Separate ordinary protection from a one-day shock's share of downside risk."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import repeated_loss as policy
import run_risk_release as source
from hybrid_persistent import ROOT,O,OUT,save,sha

PROTOCOL = ROOT/'docs/research_20261214_repeated_loss_protocol.md'
PARENT,REFS = source.PARENT,source.REFS
ARMS = ('REPEAT','LAYERED')
ORIGINAL = dict(REPEAT='NET',LAYERED='SCALED')
PAIRS = [('REPEAT','LAYERED')]
NEEDS = source.NEEDS
DEPS = [*source.DEPS,Path(policy.__file__),Path(source.__file__)]


def inputs():
    assert sha(Path(source.__file__))==sha(O/'risk_release_v1/a001/source/run_risk_release.py')
    return source.inputs()


def observations(phase,n,arms):
    roster,rows,previous = [],[],{}
    for obs,q in source.observations(phase,n):
        dt = pd.Timestamp(obs.date)
        joint = source.budget.core.decide(obs,'JOINT',previous)
        previous = joint.orders
        if not obs.active:
            continue
        l,s,*_ = source.budget.core.sleeves(obs,'BUDGET')
        roster += [(dt,k,side,w) for side,leg in ((1,l),(-1,s)) for k,w in leg.items()]
        side = 1 if obs.old_long else -1
        slow = side*joint.facts['slow']
        for arm in arms:
            floor = 0. if arm=='REPEAT' else joint.facts['hedge']
            result = policy.evaluate(q['main'],q['other'],floor,slow)
            series = [(1.-floor)*a+floor*b for a,b in zip(q['main'][-20:],q['other'][-20:])]
            check = min(source.policy.lower_rms(series[:j]+series[j+1:]) for j in range(20))
            assert abs(check-result['minimum'])<1.e-13
            rows.append(dict(date=dt,through=q['through'],arm=arm,side=side,slow_signed=slow,**result))
    basket = pd.DataFrame(roster,columns=book.KEY+['side','tail'])
    return basket.assign(equal=basket['tail']),pd.DataFrame(rows)


def design(phase,arms):
    n = 153 if phase=='validation' else 295
    r,details = observations(phase,n,arms)
    c = pd.read_parquet(PARENT/f'{phase}_allocation.parquet')
    base = c.loc[c.arm=='BASE'].set_index('date')
    active = (base.long_target+base.short_target)>0.
    intents = pd.read_parquet(PARENT/f'{phase}_intents.parquet')
    prior = pd.read_parquet(PARENT/f'{phase}_scenarios.parquet')
    alloc,orders = [c[c.arm.isin(REFS)]],[intents[intents.arm.isin(REFS)]]
    for k in arms:
        q = details.loc[details.arm==k].set_index('date')
        v = prior.loc[prior.arm==ORIGINAL[k]].set_index('date')
        assert q.index.equals(v.index) and q.index.equals(active.index[active])
        columns = ['before','limit','floor','side','slow_signed']
        np.testing.assert_allclose(q[columns+['standard']],v[columns+['hedge']],atol=1.e-12,rtol=0.)
        avg = q.hedge.groupby(q.side).transform('mean')
        np.testing.assert_allclose(avg.groupby(q.side).sum(),q.hedge.groupby(q.side).sum(),atol=1.e-12,rtol=0.)
        for name,h in [(ORIGINAL[k],q.standard),(k,q.hedge),('MATCH_'+k,avg)]:
            shares = h.where(q.side<0,1.-h).reindex(active.index,fill_value=0.)
            plan = book.decision(name,active,shares,'tail')
            order = book.orders(r,plan.loc[plan.date.isin(q.index)]).assign(arm=name)
            if name==ORIGINAL[k]:
                def nonzero(t):
                    return t[t.target>1.e-12].set_index(book.KEY+['side']).target.sort_index()
                pd.testing.assert_series_equal(nonzero(order),nonzero(intents[intents.arm==name]),
                                               check_exact=False,atol=1.e-12,rtol=0.)
            else:
                alloc.append(plan)
                orders.append(order)
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=details)


def diagnose(arms,frames,w):
    result = {}
    for k,q in frames['scenarios'].groupby('arm'):
        result[k] = dict(signal=int((q.standard-q.floor>1.e-12).sum()),mean=float(q.hedge.mean()),
                         retained=int((q.hedge-q.floor>1.e-12).sum()),
                         removed=int(((q.standard-q.floor>1.e-12)&(q.hedge-q.floor<=1.e-12)).sum()),
                         decreased=int((q.hedge<q.standard-1.e-12).sum()))
        for fee,_ in book.COSTS:
            net = w[w.fee==fee].pivot(index='date',columns='arm',values='net')
            result[k][str(fee)] = {key:float((net[k]-net[key]).mean()*1e4)
                           for key in ('BUDGET','JOINT','TREND','NET','SCALED','MATCH_'+k)}
    return result


def preflight():
    inputs()
    for floor in (0.,.03,.25):
        a = [.01]*252+[0.]*19+[.15]
        b = [-x for x in a]
        z = policy.evaluate(a,b,floor,-.01)
        assert z['minimum']==0. and z['hedge']==floor and z['standard']==.25
    first = observations('validation',60,ARMS)[1]
    full = design('validation',ARMS)['scenarios']
    pd.testing.assert_frame_equal(first,full.iloc[:len(first)],check_exact=True)
    save(OUT/'ready.json',dict(arms=ARMS,prefix=len(first),paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
