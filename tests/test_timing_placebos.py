"""Brute force for run distributions and order-level drift without overlap shortcuts."""
import itertools
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from timing_placebos import fixed_runs,paths,net_paths,shift_test


def features(z):
    return z[0],z[-1],sum(z),sum(x!=y for x,y in zip(z,z[1:]))


@pytest.mark.parametrize('selection',['1111111','0101010','0101100','1110010','1001001'])
def test_exact_support(selection):
    z = tuple(map(int,selection))
    samples,space = fixed_runs(z,4000,np.random.default_rng(34))
    exact = {row for row in itertools.product([0,1],repeat=len(z)) if features(row)==features(z)}
    assert space==len(exact)
    assert set(map(tuple,samples))==exact


def test_multi_year():
    y = np.repeat([2020,2021],10)
    active = np.arange(20)>1
    s = np.array([bool(i%4) and active[i] for i in range(20)])
    choices,info = paths(s,y,active,300)
    assert not choices[:,:2].any() and len(info)==2
    for m in choices:
        assert features(s)==features(m)


def test_exact_ledger():
    rng = np.random.default_rng(14)
    days = np.array([7,8,6,7,14,6,8])
    h = rng.uniform(size=(len(days),2,11))
    h /= h.sum(2,keepdims=True)
    h[rng.uniform(size=h.shape)<.2] = 0.
    h[0] = 0.
    returns = rng.uniform(-.12,.2,h.shape)
    z = np.array(list(itertools.product([0,1],repeat=len(days))),bool)
    def naive(row):
        previous,r = np.zeros_like(h[0]),[]
        for j,positive in enumerate(row):
            target = h[j].copy()
            target[int(positive)] = 0.
            trade = np.sum(np.abs(target-previous))*.003
            pnl = ((returns[j]*target)*np.array([[1.],[-1.]])).sum()
            realized = pnl-trade-.12*days[j]/365*target[1].sum()
            previous = target*(1.+returns[j])/(1.+realized)
            r.append(realized)
        return r
    np.testing.assert_allclose(net_paths(h,returns,days,z,30,.12),np.array([naive(x) for x in z]),rtol=0,atol=1.e-13)


def test_shift_alignment():
    u = np.random.default_rng(19).integers(2,size=148)
    r = shift_test(u,u)
    assert r['at_least']==1 and r['diagnostic']==1/27 and r['weeks']==96
    assert shift_test(np.roll(u,-1),u)['at_least']>1
