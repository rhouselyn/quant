from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import direct_pair as m
import run_direct_legs as r


def test_recovery_and_rogue_checkpoint(tmp_path):
    full, staged = tmp_path/'full.pt', tmp_path/'staged.pt'
    assert r.check_resume(full, staged)
    assert r.check_resume(full, staged)
    with pytest.raises(ValueError, match='different training'):
        m.fit(np.zeros((23,30,129),np.float32), np.zeros(23,np.float32), 43, staged, 14)


def test_two_leg_roster():
    d = pd.date_range('2017-03-03', periods=2, freq='W-FRI')
    s = pd.Index(list('abcdefghijklmnopqrstuvwxyzABCD'))
    rows = pd.DataFrame(dict(date=[d[0]]*30, symbol=s, side=[1]*20+[-1]*10))
    mask = np.ones((2,30),bool)
    z = np.random.default_rng(42).normal(size=(2,30,128)).astype('f')
    expected = r.pairs(s,d,mask,z,rows,d[:1])
    z[-1] = np.nan
    np.testing.assert_array_equal(expected, r.pairs(s,d,mask,z,rows.iloc[::-1],d[:1]))
    assert np.all(expected[0,:20,-1] == 1.) and np.all(expected[0,20:,-1] == -1.)
    with pytest.raises(ValueError, match='incomplete'):
        r.pairs(s,d,mask,z,rows.iloc[1:],d[:1])
    mask[0,7] = False
    with pytest.raises(ValueError, match='unavailable'):
        r.pairs(s,d,mask,z,rows,d[:1])


def test_signed_proxy_and_cutoff():
    rows = pd.DataFrame(dict(date=pd.Timestamp('2017-11-10'),symbol=range(30),side=[1]*20+[-1]*10))
    p = pd.DataFrame(dict(date=rows.date.iloc[0],symbol=range(125),encoder_score=1.,
                          long_r=.01,short_r=-.03,label_available_at=r.CUT-pd.Timedelta(days=1)))
    assert r.supervise(rows,p).iloc[0] == pytest.approx(.01-.03+.12*7/365)
    p.loc[29,'label_available_at'] = r.CUT
    p.loc[29,'short_r'] = 11.
    assert r.supervise(rows,p).iloc[0] == pytest.approx(.01-.03+.12*7/365)
    p.loc[27:29,'label_available_at'] = r.CUT
    assert r.supervise(rows,p).empty


def test_bounded_targets():
    z, scale = m.targets([-2.,-1.,0.,1.,2.])
    assert scale == 1.
    np.testing.assert_array_equal(z['SIGN20'], [-1.,-1.,-1.,1.,1.])
    np.testing.assert_allclose(z['SIZE20'], [-2/np.sqrt(5),-1/np.sqrt(2),0.,1/np.sqrt(2),2/np.sqrt(5)])
    with pytest.raises(ValueError):
        m.targets([np.nan])


def test_exact_readout_sum_and_frozen_projection(tmp_path):
    data = np.random.default_rng(307).normal(size=(17,30,129)).astype('f')
    t = np.ones(17, np.float32)
    p = tmp_path/'toy.pt'
    first = m.fit(data, t, 42, p, 10)
    spec = m.fit(data, t, 42, p, 12)
    for k in ('proj.bias','proj.weight'):
        assert first['weights'][k] == spec['weights'][k]
    parts, bias, score = m.explain(spec, data[:8])
    np.testing.assert_allclose(parts.sum(1)+bias, score, atol=1.e-12, rtol=0.)
    perm = np.r_[np.arange(20)[::-1],np.arange(20,30)[::-1]]
    np.testing.assert_allclose(m.explain(spec,data[:,perm])[2][:8],score,atol=1.e-12,rtol=0.)
