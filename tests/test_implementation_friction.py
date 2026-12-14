"""Check numerical thresholds and drift using an independent loop."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from implementation_friction import Drift,statistics


def test_reprice():
    rng = np.random.default_rng(7)
    shape = (50,2,40)
    q = rng.random(shape)
    q[q<.9] = 0.
    q /= q.sum(axis=(1,2))[:,None,None]
    tape = SimpleNamespace(fill=rng.random(shape)>.1,miss=rng.random(shape)<.02,
                           asset=rng.normal(0,.02,shape),days=np.full(50,7.))
    tape.asset[tape.miss] = np.nan
    projected = Drift.prepare(tape,q,.0835)
    fees = [0.,10.,12.,20.,42.533]
    grid = projected.price(fees)
    for i,f in enumerate(fees):
        last = np.zeros((2,40))
        for j,g in enumerate(q):
            own = g*tape.fill[j]
            r = np.nan_to_num(tape.asset[j])
            v = (r*own*np.array([[1.],[-1.]])).sum()-.0835*7/365*own[1].sum()
            net = v-np.abs(last-own).sum()*f/1.e4
            assert net==pytest.approx(grid[j,i],abs=1e-12)
            last = own*(1.+r)/(1.+net)
    z = projected.thresholds(10,grid[:,-1],[35,50])
    assert z[35]==pytest.approx(32.533,abs=1.e-5) and z[50]==pytest.approx(32.533,abs=1.e-5)
    assert projected.thresholds(10,grid[:,0],[50])[50]==0.
    assert projected.thresholds(10,grid[:,0]-.1,[50])[50] is None
    m = statistics(np.array([.1,-.3,.01]),365.2425)
    assert m['dd']==pytest.approx(.3)
    assert m['cagr']==pytest.approx(1.1*.7*1.01-1.)
