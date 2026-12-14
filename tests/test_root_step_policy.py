from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_step_policy as p
import root_fragility as f


def test_step_identity_and_corruptions(tmp_path):
    torch.set_num_threads(1)
    assert p.self_check(tmp_path)
    train = (torch.randn(5,50,129),torch.zeros(5),torch.ones(5))
    before = p.fit(tmp_path,44,train,11)
    assert p.fit(tmp_path,44,train,12)[:11]==before
    with pytest.raises(ValueError):
        p.fit(tmp_path,44,(train[0],train[-1],train[-1]),11)
    path = tmp_path/'44_008.pt'
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError):
        p.fit(tmp_path,44,train,11)


def test_ranks_midpoints_rounding_and_crash():
    data = np.array([[.01,.01,0.,-.1],[.01,.01,0.,.1],[np.nan]*4])
    assert np.array_equal(p.weights(data,[]),np.full(4,.25))
    np.testing.assert_allclose(p.weights(data,[0,1])*4,[1.25,1.25,.875,.625])
    data[1,0] += 1.e-15
    assert p.weights(data,[0,1])[0]==p.weights(data,[0,1])[1]
    with pytest.raises(ValueError):
        p.weights(data,[1,2])
    data[1,0] = -1.
    with pytest.raises(ValueError):
        p.weights(data,[1])


def test_calendar_prefix_unknown_and_tie(tmp_path):
    t = pd.date_range('2019-10-04',periods=32,freq='7D')
    clock = pd.DataFrame(index=t)
    clock['decision'] = t.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=18)
    clock['ready'] = clock.decision+pd.Timedelta(days=14)
    clock['active'] = np.arange(len(t))>=2
    rng = np.random.default_rng(3)
    z,net = rng.normal(0.,.01,(2,len(t),300))
    z[2] = 0.
    for arm in p.ARMS:
        result = p.record(z,net,clock,arm,0)
        assert result.latest.dtype==clock.ready.dtype
        assert not result.main_long.iloc[0]
        assert (result.effective<=300.00001).all()
        partial = net[:12].copy()
        partial[9:] = np.nan
        observed = p.record(z[:12],partial,clock.iloc[:12],arm,0)
        pd.testing.assert_frame_equal(observed,result.iloc[:10],check_exact=True)
        if arm=='W1':
            assert list(observed.n[:4])==[0,0,0,1]
        for text in result.weights:
            v = np.array(json.loads(text))
            assert abs(v.sum()-1.)<1.e-12 and v.max()<3.*v.min()
        path = tmp_path/(arm+'.parquet')
        result.to_parquet(path,index=False)
        pd.testing.assert_frame_equal(result,pd.read_parquet(path),check_exact=True)


def test_partial_week_peak_and_fees_after_shared_target():
    days = pd.date_range('2019-01-04',periods=5,freq='7D')
    tags = pd.Series(['fragile','stable','stable','cash','stable'],index=days)
    nav = [1.,1.1,1.,.92,.88,1.02]
    q = pd.DataFrame(dict(date=days[[0,0,0,1,1,2]],time=pd.date_range('2019-01-07',periods=6),
                          nav=nav,node=['start','close','week','close','week','week']))
    loss = f.decline(q,tags,.2)
    assert loss['fragile']==pytest.approx(100.*np.log(1.1))
    assert loss['stable']==pytest.approx(-100.*np.log(.88))
    assert loss['cash']==0.
    a = pd.DataFrame(dict(date=days,fee=10,arm='a',long_target=[1.,1.,1.,1.,1.],net=0.,
                          trading_cost=0.,gross_ret=0.,borrow_cost=0.))
    b = a.assign(arm='b',long_target=[0.,0.,1.,1.,1.],net=[.01,.02,-1.e-4,1.e-8,0.],
                 gross_ret=[.01,.02,0.,0.,0.],trading_cost=[0.,0.,1.e-4,-1.e-8,0.])
    frame = pd.concat([a,b,a.assign(fee=30),b.assign(fee=30)])
    res = f.c.effects(frame,'a','b')['10']
    assert (res['changed'],res['follow'])==(2,1)
    assert res['carry']!=0 and res['mean']==pytest.approx(res['same']+res['next']+res['carry'])
