"""Scenario weights and finite log-optimal choice on synthetic baskets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analogue_allocation as p
import run_analogue_policy as trial


@pytest.mark.parametrize('size',[52,53,120,355])
def test_kernel_effective_count(size):
    x = np.linspace(4,12,size)**2
    w = p.kernel(x)
    assert np.all(np.diff(w)<=0)
    assert 1./np.square(w).sum()==pytest.approx(52.)
    np.testing.assert_allclose(w,p.kernel(x*125.))
    u = p.kernel(np.zeros(size))
    assert np.allclose(u,1./size)


def test_ties_and_distant_rows():
    w = p.kernel(np.r_[np.zeros(53),np.arange(1,90)])
    assert np.all(w[:53]==1/53) and w[53:].sum()==0
    a = np.array([[0.,2.,2.],[1.,2.,1.],[2.,2.,np.nan]])
    b = np.array([[1.,46.,1.],[0.,2.,np.nan],[1e8,2.,2.]])
    values = p.distances(a,b,[2,1])
    assert values[0,1]==0. and values[1,0]==pytest.approx(.5)
    np.testing.assert_array_equal(values[:1],p.distances(a,b[:1],[2,1]))


def test_log_growth_and_cost():
    legs = {(1,'x'):.4,(1,'y'):.6,(-1,'x'):1.}
    y = np.array([[.12,-.12],[-.12,.12]])
    initial,z = p.decide(legs,{},y,[.5,.5])
    assert z['share']==.5 and z['turn']==pytest.approx(1.)
    new,a = p.decide(legs,initial,y,[.51,.49])
    assert new==initial and a['turn']==pytest.approx(0.)
    _,b = p.decide(legs,initial,y,[.51,.49],fee=0.)
    assert b['share']>.5
    _,c = p.decide(legs,initial,y,[.5,.5],switch=True)
    assert c['share']==0. and c['turn']==pytest.approx(1.)
    _,d = p.decide(legs,{},np.zeros((2,2)),[.5,.5])
    assert d['share']==.5


def test_mask_and_frozen_observation_date():
    dates = pd.date_range('2011-01-01',periods=3)
    stocks = list(range(30))
    mask = np.ones((3,30),bool)
    values = np.ones((3,30,128))
    values[0,0] = 1.e6
    mask[0,0] = False
    data = dict(dates=dates,symbols=stocks,z=values,available=mask)
    r = pd.DataFrame([(d,s,1 if s<20 else -1) for d in dates for s in stocks],columns=['date','symbol','side'])
    x,n = trial.pool(data,r,dates)
    assert x.shape==(3,256) and np.allclose(x,1.)
    assert n.tolist()==[[19,10],[20,10],[20,10]]
    values[1:] = 1500
    np.testing.assert_array_equal(trial.pool(data,r,dates[:1])[0],x[:1])
    y = np.array([[.1,-.1],[.2,-.2],[.3,-.3]])
    stat,sources = p.describe(dates,y,np.array([.5,.4,.1]))
    assert stat['edge']==pytest.approx(.32)
    assert sum(t['contribution'] for t in sources)==pytest.approx(.32)
