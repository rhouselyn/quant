"""Independent finite-state and scalar oracle checks for annual risk filtering."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import annual_scenarios as policy

YEARS = np.repeat(np.arange(2011,2018),50)
LEGS = {(1,'A'):1.,(-1,'B'):1.}


def test_mass_and_extremes():
    u = np.random.default_rng(790).random(350)
    years,a,b = policy.panel(u,YEARS)
    np.testing.assert_allclose((a**2).sum(1),7./52.,rtol=0,atol=1.e-10)
    np.testing.assert_allclose((b**2).sum(),1./52.,rtol=0,atol=1.e-10)
    assert np.all(a[years[:,None]!=YEARS]==0.)
    _,c,d = policy.panel(np.ones(len(u)),YEARS)
    np.testing.assert_allclose(c/7,d,atol=1.e-12,rtol=0)
    with pytest.raises(ValueError):
        policy.panel(u,YEARS+np.where(YEARS==2011,1,0))


def test_annual_oracle():
    rng = np.random.default_rng(572)
    x = rng.normal(size=(83,len(YEARS)))
    ys,a,b = policy.panel(rng.random(len(YEARS)),YEARS)
    out,year,r,p = policy.evaluate(x,a,b)
    for j,y in enumerate(ys):
        keep = YEARS!=y
        for matrix,v in ((a,r),(b,p)):
            actual = np.average(x[:,keep],weights=matrix[:,keep].sum(0),axis=1)
            np.testing.assert_allclose(v[:,j],actual,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(out['CONSENSUS'],np.c_[p,r].min(1),atol=1.e-14,rtol=0)


@pytest.mark.parametrize('rule',['PANEL','POOL','CONSENSUS','AVERAGE'])
def test_remove_single_profitable_year(rule):
    weights = policy.panel(np.ones(350),YEARS)
    y = np.c_[np.zeros(350),np.where(YEARS==2011,.3,-.01)]
    pos,stats = policy.decide(LEGS,{},y,weights,rule)
    assert stats['protection']==float(rule=='AVERAGE')
    assert pos==({(-1,'B'):1.} if rule=='AVERAGE' else {(1,'A'):1.})
    for left,right,expected in ((.02,.01,0.),(-.02,0.,1.),(.0,.0,0.)):
        _,q = policy.decide(LEGS,{},np.tile([left,right],(350,1)),weights,rule)
        assert q['protection']==expected


def test_cost_depends_on_own_prior():
    weights = policy.panel(np.ones(350),YEARS)
    y = np.tile([0.,.002],(350,1))
    assert policy.decide(LEGS,{(1,'A'):1.},y,weights,'PANEL')[1]['protection']==0.
    assert policy.decide(LEGS,{(-1,'B'):1.},y,weights,'PANEL')[1]['protection']==1.
