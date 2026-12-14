from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import remaining_loss as loss
from run_vote_guard import fraction


def test_vote_uses_all_steps_and_known_outcome_only():
    p = np.zeros((1,300))
    p[:,100:] = 1.
    q = p[0].copy()
    u,v = fraction(p[:0],np.array([]),q,True)
    assert u==pytest.approx(1./3)
    np.testing.assert_allclose(v,np.full(300,1./300.))
    w,t = fraction(p,np.ones(1),q,True)
    assert w<u and t[-1]/t[0]==pytest.approx(np.exp(2.))
    assert fraction(p,np.ones(1),q,False)[0]+w==pytest.approx(1.)
    with pytest.raises(ValueError):
        fraction(p,np.array([np.nan]),q,True)
    with pytest.raises(ValueError):
        fraction(p,np.ones(1),np.full(100,.5),False)


def test_peak_includes_start_and_recovered_loss():
    assert loss.drawdown([.1])==pytest.approx(.1)
    assert loss.drawdown([.1,-.2])==pytest.approx(0.)
    assert loss.drawdown([-.1,.2])==pytest.approx(.2)
    with pytest.raises(ValueError):
        loss.drawdown([.1,1.])


def test_lowest_feasible_hedge_or_best_and_no_hindsight():
    a,b = np.zeros(272),np.zeros(272)
    a[-1],b[-1] = .04,-.16
    assert loss.schedule(a,b,.03,-1.,20)['hedge']==.20
    assert loss.schedule(a,b,.03,0.,20)['hedge']==.03
    b[-1] = -.01
    assert loss.schedule(a,b,.03,-1.,20)['hedge']==.25
    a[252:267] = .20
    assert loss.schedule(a,b,.03,-1.,5)['observed']==pytest.approx(.0385)
    assert loss.schedule(a,b,.03,-1.,20)['limit']==0.
    with pytest.raises(ValueError):
        loss.schedule(a,b,0.,1.,10)


def test_grid_against_direct_paths():
    rng = np.random.default_rng(9)
    for width in (5,20):
        a,b = rng.normal(0.,.015,(2,272))
        a[-2:] = .04
        v = loss.schedule(a,b,.02,-.01,width)
        def path(h,end):
            daily = ((1.-h)*a+h*b)[end-width:end]
            nav = np.r_[1.,(1.-daily).cumprod()]
            return 1.-nav[-1]/nav.max()
        cap = np.quantile([path(.02,j) for j in range(width,253)],.90)
        options = [(i/100,path(i/100,272)) for i in range(2,26)]
        target = max(cap,min(k for h,k in options))
        desired = next(h for h,k in options if k<=target+1.e-14)
        assert v['limit']==pytest.approx(cap) and v['hedge']==desired
        assert v['after']==pytest.approx(path(desired,272))
