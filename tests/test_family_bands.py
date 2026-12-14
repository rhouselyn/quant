from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import family_bands as bands


def test_synchronized_perturbation_is_unchanged_by_a_duplicate():
    rng = np.random.default_rng(616)
    e = rng.normal(size=5000)
    v = rng.normal(size=5000)
    a = bands.limits([2.],[e+2.],[True])
    b = bands.limits([2.,6.,0.,4.],[e+2.,3*e+6.,0.*e,v+4.],[True,True,True,False])
    assert b.bp_c[0]==pytest.approx(a.bp_c[0]) and b.all_c[0]>a.bp_c[0]
    assert b.constant[2] and np.isnan(b.bp_lower[2]) and np.isnan(b.all_lower[2])
    assert b.bp_lower[1]==pytest.approx(b.bp_lower[0]*3.)
    assert np.isnan(b.bp_lower[3])


def test_intraperiod_path_must_close_on_weekly_nodes():
    days = np.array([7.,7.])
    net = [.0,.1]
    stats = bands.risk.pairs.statistics(np.array([net]),days[None,:])[0]
    x = dict(net=net,mark=.2,mark_net=[-.2,.25,0.,.1],**dict(zip(bands.risk.pairs.BASIC,stats)))
    values = bands.parse(x,np.array([2,4]),days)
    assert values[0][-1]==pytest.approx(.2)
    with pytest.raises(AssertionError):
        bands.parse(dict(x,mark_net=[-.2,.25,0.,0.]),np.array([2,4]),days)
    d = dict(first='2021-01-11 09:30',dates=['2021-01-08','2021-01-15'],
           clock=['2021-01-11 15:00','2021-01-18 09:30','2021-01-18 15:00','2021-01-25 09:30'])
    np.testing.assert_allclose(bands.elapsed(d)[1],days)
    with pytest.raises(AssertionError):
        bands.elapsed(dict(d,clock=d['clock'][::-1]))
