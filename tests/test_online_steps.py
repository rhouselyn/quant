from pathlib import Path
import sys

import json
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import online_steps as online


def test_resumes_and_detects_broken_chain(tmp_path):
    torch.set_num_threads(1)
    assert online.resume(tmp_path)
    rng = torch.Generator().manual_seed(1)
    t = torch.randn(10,50,129,generator=rng)
    data = (t,torch.zeros(10),torch.ones(10))
    records = online.fit(tmp_path,43,data,12)
    assert records==online.fit(tmp_path,43,data,12)
    with pytest.raises(ValueError):
        online.fit(tmp_path,43,(t,torch.ones(10),torch.ones(10)),12)


def calendar():
    d = pd.date_range('2018-05-04',periods=30,freq='7D')
    c = pd.DataFrame(index=d)
    c['decision'] = d+pd.Timedelta(hours=18)
    c['ready'] = c.decision+pd.Timedelta(days=14)
    c['active'] = True
    return c


def test_strict_clock_and_future_blindness():
    c = calendar()
    np.testing.assert_array_equal(online.windows(c,'PREFIX')[3],[0])
    np.testing.assert_array_equal(online.windows(c,'W1')[3],[0])
    np.testing.assert_array_equal(online.windows(c,'M1')[5],[])
    np.testing.assert_array_equal(online.windows(c,'W5')[8],[1,2,3,4,5])
    rng = np.random.default_rng(43)
    x,y = rng.uniform(size=(30,300)),rng.integers(2,size=30).astype(float)
    for key in (*online.RULES,'AVG'):
        whole = online.record(x,y,c,key)
        xx,yy = x.copy(),y.copy()
        xx[10:],yy[7:] = np.nan,np.nan
        # At date 9 only indices through 6 are eligible.
        z = online.record(xx[:10],yy[:10],c.iloc[:10],key)
        pd.testing.assert_frame_equal(whole.iloc[:10],z)
        assert whole.effective.min()>=1. and whole.effective.max()<300.0001


def test_mature_and_empty_time_columns_survive_parquet(tmp_path):
    c = calendar()
    for k in ('decision','ready'):
        c[k] = c[k].dt.tz_localize('Asia/Shanghai')
    probs = np.full((30,300),.51)
    actual = np.zeros(30)
    parts = [online.record(probs,actual,c,k) for k in (*online.RULES,'AVG')]
    for p in parts:
        assert p.latest.dtype==p.earliest.dtype==c.ready.dtype
    frame = pd.concat(parts,ignore_index=True)
    path = tmp_path/'scenarios.parquet'
    frame.to_parquet(path,index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True)
    assert parts[-1].latest.isna().all() and parts[0].earliest.notna().any()
    assert (frame.latest.dropna()<frame.loc[frame.latest.notna(),'decision']).all()


def test_uniform_when_unknown_and_loss_order():
    p = np.full((4,300),.5)
    p[0,0],p[0,2] = 1.,0.
    y = np.array([1.,np.nan,np.nan,np.nan])
    v,w = online.decision(p,y,np.array([],int),1)
    assert v==.5
    np.testing.assert_allclose(w,1./300)
    _,w = online.decision(p,y,np.array([0]),1)
    assert np.isclose(w[0]/w[2],np.exp(2.))
    with pytest.raises(ValueError):
        online.decision(p,y,np.array([0,1]),1)


def test_missing_training_labels_are_not_replaced(tmp_path):
    c = calendar()
    c.loc[c.index[:2],'active'] = False
    x = np.full((len(c),300),.501)
    y = np.ones(len(c))
    x[:2],y[:2] = np.nan,np.nan
    trace = online.record(x,y,c,'PREFIX')
    assert trace.n.iloc[0]==0 and len(trace)==28
    assert all(abs(sum(json.loads(v))-1.)<1.e-12 for v in trace.weights)
    with pytest.raises(ValueError):
        online.windows(c,'unknown')
