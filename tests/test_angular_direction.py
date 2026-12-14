from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import angular_direction as k


def test_manual_features():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(14,18))
    x[:,:3] = .2
    y = rng.normal(size=(14,2))
    rule = json.loads(json.dumps(k.fit(x,y)))
    z = k.units(x,rule['center'],rule['scale'])
    assert not z[:,0].any()
    feats = np.column_stack([z.reshape(14,-1),np.einsum('ijk,ijl->ijkl',z,z).reshape(14,-1)])/np.sqrt(12)
    centered = feats-feats.mean(0)
    beta = np.linalg.solve(centered.T@centered+np.eye(feats.shape[1]),centered.T@(y-y.mean(0)))
    pred,parts = k.estimate(x,x,rule)
    np.testing.assert_allclose(pred,y.mean(0)+centered@beta,atol=1.e-12)
    np.testing.assert_allclose(pred+rule['alpha'],y,atol=1.e-12)
    np.testing.assert_allclose(parts[:,0],0.,atol=0.)


def test_forecast_prefix_and_time_windows():
    dates = pd.date_range('2004-05-15','2017-12-15',freq='4W')
    rng = np.random.default_rng(10)
    x = rng.normal(size=(len(dates),12))
    y = k.supervised(rng.normal(size=len(dates)))
    original = k.historical(x,y,dates)
    y[dates.year>=2016] += 10.
    future = k.historical(x,y,dates)
    assert original[:7]==future[:7]
    assert all(v['last']<=str(v['year']-1)+'-11-30' for v in original)
    coeff = k.fit(x[:23],y[:23])
    pred = k.estimate(x[:23],x[23:],coeff)[0]
    np.testing.assert_array_equal(pred[:17],k.estimate(x[:23],x[23:40],coeff)[0])


def test_signal_independence_and_ties():
    y = k.supervised([0.,.02,-.01])
    assert list(y[:,1])==[1.,1.,-1.]
    t = k.targets([[.1,.2],[.2,-.1],[0.,0.],[-1.,1.]])
    assert list(t['DUAL'])==[1.,.5,0.,.5]
    with pytest.raises(ValueError):
        k.targets([[0.,float('nan')]])
    with pytest.raises(ValueError):
        k.supervised([np.inf])
