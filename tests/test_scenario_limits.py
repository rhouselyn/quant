"""Synthetic checks for the ex-ante shock projection, independent of stock prices."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from scenario_limits import allocate, reference_lp, tail_average


def test_tail_average_partial_weight():
    assert tail_average(np.arange(252))==pytest.approx((sum(range(240,252))+.6*239)/12.6)
    assert tail_average([1.,4.,5.],.5)==pytest.approx(14/3)
    assert tail_average([1.,3.],1.)==2.
    assert tail_average([1.,3.])==pytest.approx(3.)


@pytest.mark.parametrize('a,b,budget,lo,hi,want',[
    ([-.05],[-.02],.01,.15,.5,[.85,.15]),
    ([.12],[-.08],.09,0,.5,[.85,.15]),
    ([.12],[.11],.06,0,0,[.5,0.]),
    ([.12],[.12],.06,.25,.5,[.375,.125]),
    ([.1,.02],[0.,.32],.04,0,.5,[.4,.1]),
    ([.12],[-.12],0.,0,.5,[.5,.5]),
    ([.12],[.15],0.,0,.5,[0.,0.]),
    ([.02,.01],[.02,.01],.02,0,.5,[1.,0.]),
    ([.02],[.20],.02,.2,.5,[.02*.8/.056,.02*.2/.056])])
def test_edges(a,b,budget,lo,hi,want):
    q=allocate(a,b,budget,lo,hi)
    np.testing.assert_allclose([q.main,q.opposite],want,rtol=0,atol=1e-11)
    np.testing.assert_allclose(reference_lp(a,b,budget,lo,hi),want,rtol=0,atol=1e-10)


def test_elimination_matches_two_linear_programs():
    rng = np.random.default_rng(818)
    for i in range(100):
        x = rng.normal(0.,.04,(2,i+1))
        hi = .5 if i%5 else 0.
        lo = rng.uniform(0.,hi)
        budget = rng.uniform(.001,.12)
        expected = reference_lp(*x,budget,lo,hi)
        v = allocate(*x,budget,lo,hi)
        np.testing.assert_allclose(expected,[v.main,v.opposite],rtol=0,atol=1e-9)
        assert 0<=v.adverse<=budget+1e-12
        assert v.main+v.opposite+v.cash==pytest.approx(1.)
        scale = rng.uniform(.02,12.)
        y = allocate(*(scale*x[:,::-1]),scale*budget,lo,hi)
        np.testing.assert_allclose(expected,[y.main,y.opposite],rtol=0,atol=1e-9)


def test_invalid_data_are_not_zero_risk():
    for a,b,c in [([],[],.1),([np.nan],[1.],.1),([1.],[],.1),([1.],[1.],-.1)]:
        with pytest.raises(ValueError):
            allocate(a,b,c)
    with pytest.raises(ValueError):
        tail_average([1.,np.inf])

