from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hybrid_decision import Observation,decide,replay,sleeves,valuation,turnover
import run_net_hedge as old


def observation(i=0,long=True,offset=5):
    names = [str(n) for n in range(30)]
    return Observation(f'2022-01-{i+1:02}',True,long,{k:.05 for k in names[:20]},
                       names[:10],names[offset:offset+10],.5,-.015,{k:(-.04,.02) for k in names})


@pytest.mark.parametrize('n',range(11))
def test_short_basket_and_order(n):
    o = observation(long=False,offset=n)
    full = decide(o,'BUDGET')
    assert full.facts['short_replaced']==pytest.approx(min(n*.05,.10))
    assert len(full.orders)==10+n and sum(full.orders.values())==pytest.approx(1.)
    opposite = decide(replace(o,old_long=True),'TAIL',full.orders)
    assert opposite.facts['turn']==pytest.approx(2.)


def test_no_consensus_and_no_eligibility():
    o = observation()
    protected = decide(o,'BOUND')
    assert protected.facts['hedge']>0.
    assert protected.facts['benefit']==pytest.approx(protected.facts['adverse_gain']-protected.facts['fee']-protected.facts['risk'])
    conflicting = decide(replace(o,trend=.02),'BOUND',protected.orders)
    assert conflicting.facts['reason']=='no_consensus' and conflicting.facts['hedge']==0.
    cash = decide(replace(o,active=False),'BOUND',protected.orders)
    assert not cash.orders and cash.facts['turn']==pytest.approx(1.)
    with pytest.raises(ValueError):
        decide(o,'LINK')
    with pytest.raises(ValueError):
        decide(replace(o,p6=['x']*10),'TAIL')
    with pytest.raises(ValueError):
        list(replay([o,o],['TAIL']))


def test_borrow_is_added_once():
    obs = replace(observation(),forecasts={str(n):(0.,0.) for n in range(30)},trend=0.)
    o = decide(obs,'BOUND')
    assert o.facts['fast']==o.facts['slow']==pytest.approx(.12*7/365)
    assert o.facts['hedge']==0.


def test_independent_rule_replicates_original_grid_and_link():
    rng = np.random.default_rng(42)
    observations,states,rosters = [],[],[]
    for i in range(28):
        o = observation(i,i%3!=1,i%11)
        o = replace(o,trend=rng.normal()*.02,probability_up=float(rng.uniform()),
                    forecasts={str(n):tuple(rng.normal([-.03,.03],[.02,.02])) for n in range(30)})
        observations.append(o)
        l,s,*_ = sleeves(o,'BOUND')
        state = valuation(o,l,s)
        states.append(dict(date=o.date,active=True,old_sign=1. if o.old_long else -1.,
                           fast=state['fast'],slow=state['slow'],risk=state['variance']))
        for k,r in [(1,l),(-1,s)]:
            rosters.extend(dict(date=o.date,side=k,symbol=v,tail=w) for v,w in r.items())
    ref = old.solve(pd.DataFrame(rosters),pd.DataFrame(states).set_index('date'),'BOUND')
    actual = list(replay(observations,['BOUND']))
    linked = list(replay(observations,['LINK']))
    assert any(i.facts['hedge']!=0. for i in actual)
    for row,link,(_,r) in zip(actual,linked,ref.iterrows()):
        assert link.facts['hedge']==row.facts['hedge']
        assert all(row.facts[k]==pytest.approx(v) for k,v in r.items())
    assert turnover({(1,'x'):1.},{(-1,'x'):1.})==2.
