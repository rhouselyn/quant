"""Small scalar dynamic program, choice stability and calendar guards."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import continuation_value as c


def test_turnover_as_direct_portfolios():
    rng = np.random.default_rng(512)
    grid = np.arange(11)*.1
    for _ in range(12):
        l,s = rng.integers(21),rng.integers(11)
        cost = c.charge(l/20.,s/10.,grid)
        for i,h in enumerate(grid):
            now = np.r_[np.full(20,(1.-h)/20),np.zeros(20),np.full(10,h/10),np.zeros(10)]
            for j,q in enumerate(grid):
                nxt = np.r_[np.zeros(20-l),np.full(20,(1.-q)/20),np.zeros(l),
                            np.zeros(10-s),np.full(10,q/10),np.zeros(s)]
                assert cost[i,j]==pytest.approx(abs(nxt-now).sum())


def test_later_decision_scalar():
    y = np.array([[.04,-.04],[-.02,.015],[-.05,.045]])
    w = np.array([.46,.38,.16])
    grid = np.arange(6)/5.
    out = c.continuation(.75,.4,y,w,grid)
    for mode,options in {'PLAN':grid,'SWITCH':[0.,1.],'RETURN':[0.]}.items():
        ref = []
        for h in grid:
            row = []
            for q in options:
                t = 2.-2.*(.75*min(1.-h,1.-q)+.4*min(h,q))
                row.append(sum(v*np.log1p((1.-q)*a+q*b-.003*t) for v,(a,b) in zip(w,y)))
            ref.append(max(row))
        np.testing.assert_allclose(out[mode],np.array(ref)-ref[0],atol=1.e-14,rtol=0)


@pytest.mark.parametrize('rule',['PLAN','SWITCH','RETURN','NOW'])
def test_no_retention(rule):
    y = np.tile([.01,-.01],(7,1))
    w = np.ones(7)/7
    value = c.continuation(0.,0.,y,w)
    assert all(np.max(np.abs(q))<1.e-13 for q in value.values())
    values = {k:np.tile(q,(7,1)) for k,q in value.items()}
    pos,v = c.choose({(1,'A'):1.,(-1,'B'):1.},{},y,w,np.arange(7),values,rule)
    assert v['short']==0. and v['future']==0. and pos=={(1,'A'):1.}


def test_block_boundaries_and_crossfit(monkeypatch):
    dates = pd.DatetimeIndex([d for yr in range(2000,2007) for d in pd.date_range(f'{yr}-01-01',periods=12,freq='7D')])
    full = pd.DataFrame({'l':.8,'s':.5},index=dates)
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(len(dates),17)),index=dates).drop(dates[2])
    y = np.tile([.01,-.01],(len(x),1))
    seen = []
    def spy(train,query):
        assert not set(train.index.year)&set(query.index.year)
        seen.extend(query.index)
        return np.full((len(query),len(train)),1./len(train))
    monkeypatch.setattr(c,'annual_weights',spy)
    result,valid = c.build(x,y,full)
    assert not valid[1] and not valid[-1] and dates[3] not in seen
    assert np.all(result['PLAN'][~valid]==0.)
