"""Change the time horizon of protection, holding the original binary direction fixed."""
import csv
import json
from itertools import islice
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import risk_decision as budget
import risk_window_rule as policy
from hybrid_persistent import ROOT,OUT,O,save,sha,read

PROTOCOL = ROOT/'docs/research_20261214_risk_release_protocol.md'
PARENT = O/'net_exposure_v1/a001'
BASE = ROOT/'docs/evidence/20261213_policy_rebuild'
RISK = ROOT/'docs/evidence/20261214_risk_rebuild'
REFS = {k:PARENT for k in ('BASE','TAIL','BUDGET','JOINT','TREND','NET','SCALED')}
ARMS = ('WEEK','BOTH','RELATIVE')
PAIRS = [('WEEK','BOTH'),('BOTH','RELATIVE')]
NEEDS = ['risk_rebuild_a002_report','net_exposure_a001_report','policy_rebuild_a001_report']
DEPS = [Path(m.__file__) for m in (budget,budget.core,policy)]


def inputs():
    paths = fixed.parent(PARENT,'net_exposure',['allocation','intents','scenarios','weekly'])
    for root,name in [(BASE,'_observations.jsonl'),(RISK,'_shocks.csv')]:
        hashes = read(root/'archive.json')
        paths.append(root/'archive.json')
        for f in ('receipts.json','summary.json','validation'+name,'continuous'+name):
            assert sha(root/f)==hashes[f]
            paths.append(root/f)
    return paths


def observations(phase,n):
    key = 'validation' if phase=='validation' else 'continuous'
    with (BASE/(key+'_observations.jsonl')).open(encoding='utf-8-sig') as f, \
         (RISK/(key+'_shocks.csv')).open(encoding='utf-8-sig',newline='') as g:
        obs = (budget.core.Observation(**json.loads(v)) for v in islice(f,n))
        shocks = budget.inputs(islice(csv.DictReader(g),n))
        for v,q in zip(obs,shocks,strict=True):
            assert q['date']==v.date and budget.fingerprint(v)==q['fingerprint']
            if v.active:
                assert q['through'] and q['through']<=v.date
            yield v,q


def signals(phase,n,arms):
    roster,rows = [],[]
    for obs,q in observations(phase,n):
        d = pd.Timestamp(obs.date)
        if not obs.active:
            continue
        l,s,_,_,_ = budget.core.sleeves(obs,'BUDGET')
        roster.extend((d,symbol,side,weight) for side,leg in ((1,l),(-1,s)) for symbol,weight in leg.items())
        side = 1 if obs.old_long else -1
        slow = side*(obs.trend+.12*7/365)
        status = policy.assess(q['main'],q['other'],slow,side)
        for arm in arms:
            h = status[arm]
            assert 0.<=h<=.25
            recent = [(1.-h)*x+h*y for x,y in zip(q['main'][-20:],q['other'][-20:])]
            rows.append(dict(date=d,arm=arm,side=side,through=q['through'],hedge=h,slow_signed=slow,
                        after=policy.lower_rms(recent),**status))
    z = pd.DataFrame(roster,columns=book.KEY+['side','tail'])
    z['equal'] = z['tail']
    return z,pd.DataFrame(rows)


def design(phase,arms):
    n = 153 if phase=='validation' else 295
    r,v = signals(phase,n,arms)
    base = pd.read_parquet(PARENT/f'{phase}_allocation.parquet')
    prior = pd.read_parquet(PARENT/f'{phase}_intents.parquet')
    original = pd.read_parquet(PARENT/f'{phase}_scenarios.parquet')
    old = original[original.arm.eq('NET')].set_index('date')
    new = v[v.arm.eq(arms[0])].set_index('date')
    assert old.index.equals(new.index)
    np.testing.assert_array_equal(old.side,new.side)
    np.testing.assert_allclose(old[['before','limit','hedge','slow_signed']],
                    new[['d20','q20','h20','slow_signed']],atol=1.e-12,rtol=0.)
    primary = base[base.arm.eq('BASE')].set_index('date')
    active = primary.long_target.add(primary.short_target).gt(0.)
    assert active.index[active].equals(new.index) and len(active)==n
    # The same BUDGET baskets must reproduce NET orders, including its separate short sleeve.
    def materialize(name,side,h):
        share = h.where(side<0.,1.-h).reindex(active.index,fill_value=0.)
        q = book.decision(name,active,share,'tail')
        x = q[q.date.isin(new.index)]
        return q,book.orders(r,x).assign(arm=name)
    _,rebuilt = materialize('NET',new.side,new.h20)
    def as_table(frame):
        f = frame[frame.target>1.e-12]
        return f.set_index(book.KEY+['side']).target.sort_index()
    pd.testing.assert_series_equal(as_table(rebuilt),as_table(prior[prior.arm.eq('NET')]),
            check_dtype=False,check_exact=False,rtol=0.,atol=1.e-12)
    alloc = [base[base.arm.isin(REFS)]]
    intents = [prior[prior.arm.isin(REFS)]]
    for k in arms:
        info = v[v.arm==k].set_index('date')
        avg = info.hedge.groupby(info.side).transform('mean')
        np.testing.assert_allclose(avg.groupby(info.side).sum(),info.hedge.groupby(info.side).sum(),
                                   atol=1.e-12,rtol=0.)
        for name,h in ((k,info.hedge),('MATCH_'+k,avg)):
            plan,order = materialize(name,info.side,h)
            alloc.append(plan)
            intents.append(order)
    return dict(scenarios=v,allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(intents,ignore_index=True))


def diagnose(arms,frames,w):
    result = {}
    for k,q in frames['scenarios'].groupby('arm'):
        result[k] = dict(weeks=len(q),hedged=int(q.hedge.gt(0).sum()),mean=float(q.hedge.mean()),
            maxed=int(q.hedge.eq(.25).sum()),removed=int((q.h20.gt(0)&q.hedge.eq(0)).sum()),
            changed=int((q.h20-q.hedge).abs().gt(1.e-12).sum()))
        for fee,_ in book.COSTS:
            p = w[w.fee==fee].pivot(index='date',columns='arm',values='net')
            result[k][str(fee)] = {key:float((p[k]-p[key]).mean()*1.e4)
                for key in ('NET','BUDGET','TREND','MATCH_'+k)}
    return result


def preflight():
    inputs()
    a = [.01]*252+[.03]*15+[-.02]*5
    q = policy.assess(a,[-x for x in a],-.02,1)
    assert q['h20']==.25 and all(q[k]==0. for k in ARMS)
    first = signals('validation',60,ARMS)[1]
    full = design('validation',ARMS)['scenarios']
    pd.testing.assert_frame_equal(first,full.iloc[:len(first)],check_exact=True)
    save(OUT/'ready.json',dict(keys=ARMS,prefix=len(first),paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])
