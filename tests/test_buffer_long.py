from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_buffer_long as policy


def sample():
    symbols = [f'{i:03}' for i in range(20)]
    proposal = np.arange(1.,21.)/210.
    old = np.full(20,.05)
    reset = policy.project(symbols,proposal,{},'FRESH')[0]
    return pd.DataFrame(dict(symbol=symbols,proposal=proposal,reset=reset,weight=old))


def test_virtual_book_memory_is_not_a_full_sized_plan():
    q = sample()
    p = dict.fromkeys(q.symbol,.05)
    a,x,_ = policy.project(q.symbol,q.proposal,p,'ONBOOK')
    b,y,_ = policy.project(q.symbol,q.proposal,{k:.2*v for k,v in p.items()},'ONBOOK')
    f,z,_ = policy.project(q.symbol,q.proposal,p,'FRESH')
    np.testing.assert_allclose((x.sum(),y.sum(),z.sum()),[1.,.2,0.])
    assert not np.allclose(a,b)
    np.testing.assert_allclose(b,f)
    np.testing.assert_allclose(f,q.reset)
    for weights in (a,b,f):
        assert abs(sum(weights)-1.)<1.e-12 and weights.min()>=.025 and weights.max()<=.075+1.e-12
    with pytest.raises(ValueError):
        policy.project([1]*20,q.proposal,p,'FRESH')


def test_live_state_uses_only_last_issued_long_targets_and_clears_cash(monkeypatch):
    monkeypatch.setattr(policy.legs,'hedge',lambda up,trend,a,b:trend)
    q = sample()
    cases = [(i,up,h,h,np.zeros((272,20)),np.zeros(272),q) for i,(up,h) in
                   enumerate([(True,0.),(False,.2),(False,0.),(True,0.),(True,.1)])]
    cases.insert(4,None)
    f,long = policy.simulate('ONBOOK',cases)
    assert f.after.tolist()==['initial','long','protected','short','cash']
    np.testing.assert_allclose(f.prior_share,[0.,1.,.2,0.,0.])
    np.testing.assert_allclose(f.overlap,f.prior_share)
    for date in (0,3,4):
        np.testing.assert_allclose(long[long.date==date].unit,q.reset)
    for stop in (1,2,3,4,5):
        early,targets = policy.simulate('ONBOOK',cases[:stop])
        pd.testing.assert_frame_equal(early,f[:len(early)])
        pd.testing.assert_frame_equal(targets,long[:len(targets)])


def test_losses_depend_on_symbol_and_side():
    g = pd.DataFrame(dict(symbol=['Y','X','X'],side=[1,1,-1],unit=[.2,.8,1.]))
    r = np.array([[.03,-.01],[-.04,.05]])
    cols = pd.Index(['X','Y'])
    np.testing.assert_allclose(policy.legs.losses(g,cols,r,1),[-.022,.022])
    np.testing.assert_allclose(policy.legs.losses(g,cols,r,-1),[.03,-.04])
    with pytest.raises(AssertionError):
        policy.legs.losses(g,pd.Index(['X','Z']),r,1)
