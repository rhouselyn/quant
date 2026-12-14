import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import hybrid_decision as reference
import independent_portfolio as independent
import risk_decision as risk


def example():
    b = {f'A{i}':.05 for i in range(20)}
    a = [f'B{i}' for i in range(10)]
    t = [f'B{i}' for i in range(4,14)]
    return dict(date='2022-05-27',active=True,b0=b,p6=a,t2=t,
                trend=-.035,probability_up=.1,forecasts={k:(-.05,.01) for k in set(b)|set(a)|set(t)})


def losses():
    z = [.01]*252+[.025]*20
    return dict(date='2022-05-27',through='2022-05-26',long=z,short=[-t for t in z])


@pytest.mark.parametrize('long',[True,False])
def test_same_economic_rules_when_feeding_an_identical_sign(long):
    raw = example()
    v = 1. if long else -1.
    if not long:
        raw.update(trend=.035,probability_up=.9)
    scores = [v,-v*.4,v*.7]
    no_head = independent.Market.pretrade(raw)
    a,prior = independent.targets(no_head,scores,losses(),{})
    m = reference.Observation(**raw,old_long=long)
    for name in ('TAIL','BUDGET','JOINT'):
        actual = a['X'+name][0]
        expected = reference.decide(m,name).orders
        assert set(actual)==set(expected)
        assert max(abs(actual[k]-expected[k]) for k in actual)<1.e-12
    shock = losses()
    shock.update(fingerprint=risk.fingerprint(m),main=shock['long' if long else 'short'],
                 other=shock['short' if long else 'long'])
    ref = risk.decide(m,shock,'TREND',{},reference.decide(m,'JOINT'))
    assert ref.orders==a['XTREND'][0]
    assert prior==a['XJOINT'][0]


def test_user_direction_is_the_only_direction_and_input_order_is_fixed():
    raw = example()
    original = independent.Market.pretrade(raw)
    for score in (-1e5,1e5):
        poisoned = independent.Market.pretrade(dict(**raw,old_long=score>0,fixed_5=score,realized=score))
        assert poisoned==original
        assert independent.targets(poisoned,[1.,2.,3.],losses(),{})==independent.targets(
            original,[1.,2.,3.],losses(),{})
    assert independent.consensus([0,0,0])==(0.,1.)
    assert independent.consensus([2.,2.,-2.])[1]==pytest.approx(2./3.)
    with pytest.raises(ValueError):
        independent.consensus([np.inf,0.,1.])
    with pytest.raises(ValueError):
        independent.targets(original,[1.,2.,3.],dict(losses(),through='2022-05-29'),{})


def test_vote_interpolates_only_additional_protection_and_cash_clears():
    raw = example()
    raw['forecasts'] = {k:(.03,.02) for k in raw['forecasts']}
    data = independent.Market.pretrade(raw)
    for scores in ([1.,1.,1.],[.2,-.3,.25]):
        q,_ = independent.targets(data,scores,losses(),{})
        h = q['XVOTE'][1]
        assert h['floor']==0. and h['full_guard']==.25
        assert h['hedge']==pytest.approx(.25*h['disagreement'])
        assert all(abs(sum(order.values())-1.)<1.e-12 for order,meta in q.values())
    raw['active'] = False
    assert independent.targets(independent.Market.pretrade(raw),None,None,{(1,'A1'):1.})==({},{})
