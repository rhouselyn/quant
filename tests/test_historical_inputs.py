from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import historical_inputs as h


def test_preclose_bar_and_missing_week_only_carry_backward_data():
    d = pd.DataFrame(dict(date=pd.to_datetime(['2023-01-06','2023-01-09','2023-01-13','2023-01-23']),
                   open=[1.,1.,1.5,5.],close=[1.,1.5,2.,9.],volume=1.,amount=[2.,3.,4.,8.]))
    d['high'],d['low'] = d.close,d.open
    cal = pd.date_range('2023-01-06',periods=4,freq='W-FRI')
    y = h.one(d,cal)
    pd.testing.assert_frame_equal(y.iloc[:3],h.one(d.assign(target=1000.),cal[:3]),check_exact=True)
    np.testing.assert_allclose(y.dfront.iloc[1],np.log(1.5)-np.log(2./1.5))
    assert y.d_mon.iloc[1]==y.d_mon.iloc[2] and not y.observed.iloc[2] and not np.isfinite(y.close.iloc[2])
    assert 'target' not in y
    with pytest.raises(ValueError):
        h.one(pd.concat([d,d],ignore_index=True),cal)
    assert not h.one(d,pd.date_range('2001-01-05',periods=10,freq='W-FRI')).observed.any()


def test_coverage_is_causal_and_excludes_incomplete_current_stock():
    r = np.random.default_rng(720)
    x = r.normal(size=(73,5,30))
    z = r.normal(size=(73,6))
    q = np.ones((73,5),bool)
    q[:8,2] = False
    q[:9,3] = False
    x[39,4,5] = np.nan
    a,b,c = h.normalize(x,q,z,34)
    assert c[39].tolist()==[True,True,True,False,False]
    assert not c[:39].any()
    np.testing.assert_array_equal(a[38,4],a[39,4])
    for v,w in zip(h.normalize(x[:54],q[:54],z[:54],34),(a,b,c),strict=True):
        np.testing.assert_array_equal(v,w[:54])


def test_blacklisted_next_ten_can_never_be_short():
    s = np.arange(70)[::-1]
    names = np.asarray([str(i)+'.SS' for i in range(70)])
    valid = np.ones(70,bool)
    assert not h.choose(s,valid,names,{str(j) for j in range(50)})
    choice = h.choose(s,valid,names,{str(j) for j in range(70)})
    assert choice==list(range(40))+list(range(69,59,-1))
    assert not h.choose(s,valid,names,set())
    x = h.ranks(np.stack([s.astype(float)]*2),np.stack([valid,~valid]))
    assert np.isnan(x[1]).all() and abs(x[0].mean())<1.e-6
