from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import long_tail as tail


def test_projection_preserves_budget_caps_and_intersection():
    p = np.array([.06]*10+[.04]*10)
    ref = np.full(20,.05)
    v,_ = tail.project(p,ref)
    np.testing.assert_allclose(v,ref,atol=1.e-12,rtol=0)
    v,_ = tail.project(p,np.zeros(20))
    np.testing.assert_allclose(v,p,atol=1.e-12,rtol=0)
    q,_ = tail.project(np.r_[1.,np.zeros(19)],ref)
    assert np.isclose(q.max(),.075) and q.min()>=.025 and abs(q.sum()-1.)<1.e-12
    with pytest.raises(ValueError):
        tail.project(p,ref*2.)


def test_partial_names_and_missing_last_day_are_held_at_equal_before_projection():
    x = np.zeros((20,32,7),dtype='float32')
    x[:3,-24:,-1] = 1.
    x[2,-1,-1] = 0.
    nets = [tail.Tail().eval() for _ in range(2)]
    v,known,_ = tail.forecast(x,nets)
    assert np.flatnonzero(known).tolist()==[0,1]
    np.testing.assert_array_equal(v[2:],.05)
    x[0,-1,-1] = 0.
    np.testing.assert_array_equal(tail.forecast(x,nets)[0],.05)


def test_prefix_does_not_read_later_prices():
    torch.set_num_threads(1)
    x = np.zeros((33,20,7),dtype='float32')
    x[:-1,:,-1] = 1.
    x[-1] = np.nan
    names = [f'{i:06d}' for i in range(20)]
    dates = pd.date_range('2020-01-01',periods=33)
    nets = [tail.Tail().eval(),tail.Tail().eval()]
    d,r = tail.at_date(dict(x=x,names=names,dates=dates),dates[-2],names,{},nets)
    assert r['session']==dates[-2] and len(d)==20
    with pytest.raises(ValueError):
        tail.at_date(dict(x=x,names=names,dates=dates),dates[-1],names,{},nets)
