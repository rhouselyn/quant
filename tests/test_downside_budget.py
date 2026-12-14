"""Reference scalar checks, infeasibility, direction and cash treatment."""
from pathlib import Path
import sys
import math
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import downside_budget as risk


def test_reference():
    rng = np.random.default_rng(3617)
    def rms(q):
        return math.sqrt(math.fsum(max(z,0.)**2 for z in q)/20)
    for n in range(26):
        a,b = rng.standard_normal((2,272))
        a[-20:] += .25
        q = [(1-n/100.)*x+(n/100.)*y for x,y in zip(a[:252],b[:252])]
        d = sorted(rms(q[i:i+20]) for i in range(233))
        target = .2*d[208]+.8*d[209]
        options = [(rms([(1-i/100.)*x+i/100.*y for x,y in zip(a[-20:],b[-20:])]),i/100.)
                   for i in range(n,26)]
        best = next((p for p in options if p[0]<=target+1e-14),min(options))
        out = risk.protect(a,b,n/100.)
        np.testing.assert_allclose([out['limit'],out['after'],out['hedge']],[target,*best],atol=1.e-12,rtol=0)


def test_limits_and_cash():
    a = np.r_[np.full(252,.02),np.full(20,.03)]
    b = np.r_[np.full(252,.02),np.full(20,-.02)]
    q = risk.protect(a,b,.05)
    assert q['feasible'] and q['breach'] and q['hedge']==.2
    assert risk.allocate(q,False,'TREND')['other']==.05
    assert risk.allocate(q,True,'TREND')==risk.allocate(q,False,'DOWNSIDE')
    r = risk.allocate(q,True,'CASH')
    np.testing.assert_allclose([r['main'],r['other'],r['cash']],[.65,.05,.30])
    assert risk.protect(b,a,.05)['hedge']==.05
    assert risk.protect(a,a,.07)['hedge']==.07
    assert risk.protect(a,b,.25)['hedge']==.25


def test_infeasible():
    a = np.r_[np.zeros(252),np.full(20,.10)]
    q = risk.protect(a,-a,.03)
    assert not q['feasible'] and q['hedge']==.25
    assert risk.protect(a,2*a,.03)['hedge']==.03
    assert risk.protect(-a,-a,.03)['hedge']==.03


@pytest.mark.parametrize('bad',[-.01,.26,.075])
def test_invalid(bad):
    with pytest.raises(ValueError):
        risk.protect(np.zeros(272),np.zeros(272),bad)
    with pytest.raises(ValueError):
        risk.protect(np.zeros(271),np.zeros(272),.1)
    with pytest.raises(ValueError):
        risk.protect(np.full(272,np.nan),np.zeros(272),.1)
