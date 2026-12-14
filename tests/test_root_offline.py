from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_offline as off


def rows(p):
    return [dict(symbol='shared',side=side,weight=w) for side,w in ((1,p),(-1,1.-p)) if w]


@pytest.mark.parametrize("weight",[0.,.01,.20,.25,.50,.75,.99,1.])
@pytest.mark.parametrize("pct",off.LEVELS)
def test_algebra_uses_planned_direction_and_never_adds_cash_back(weight,pct):
    p = pct/100.
    plan = rows(weight)
    for mode in off.MODES:
        data = off.adjust(plan,pct,mode)
        if pct==100:
            assert data['targets']==plan
        expected = weight if mode=='basic' else (weight-(1.-p)*(1.-weight) if weight>=.5 else weight*p)
        assert data['long']==pytest.approx(expected)
        assert data['short']==pytest.approx((1.-weight)*p)
        assert data['gross']+data['cash']==pytest.approx(1.)
        assert all(r['weight']>0. for r in data['targets'])
        if mode=='reserve':
            assert not data['reversed']
    assert plan==rows(weight)


def test_shortage_and_bad_inputs():
    goal = rows(.2)
    assert off.adjust(goal,0,'basic')['reversed']
    stop = off.adjust(goal,0,'reserve')
    assert stop['neutral'] and stop['cash']==1. and not stop['targets']
    for pct in [True,False,12,101,1.,None,'50']:
        with pytest.raises(ValueError):
            off.adjust(goal,pct,'basic')
    for orders in [goal+goal,[dict(goal[0],weight=-1.)],[dict(goal[0],weight=float('nan'))],
                   [dict(goal[0],side=True)],[goal[0]]]:
        with pytest.raises(ValueError):
            off.adjust(orders,100,'reserve')
    with pytest.raises(ValueError):
        off.adjust(goal,50,'unknown')


def test_unavailable_week_is_not_a_short():
    item = dict(version='plain/1',market=dict(active=False,date='2018-01-05'),features=None,shock=None)
    for k in off.RULES:
        q = off.run(item,{},k,0,'reserve',0)
        assert q['cash']==1. and q['decision'] is None and q['neutral'] and q['targets']==[]
