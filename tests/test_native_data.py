from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import native_data as data


def test_only_available_stocks_use_data_known_at_that_time():
    x = np.random.default_rng(5).normal(size=(150,40,30))
    flag = np.ones(x.shape[:2],bool)
    flag[:17,1] = False
    flag[79-4:80,2] = False
    x[79,7] = np.nan
    original = data.normalize(x,flag)
    assert not original[2][:79].any()
    assert not original[2][79,[1,2,7]].any() and original[2][79,3]
    for early,full in zip(data.normalize(x[:98],flag[:98]),original,strict=True):
        np.testing.assert_array_equal(early,full[:98])
    x[98:] = 0.
    np.testing.assert_array_equal(data.normalize(x,flag)[0][:98],original[0][:98])
    assert np.isfinite(original[0]).all()


def test_venue_timing_and_suspension():
    names = ['000001.SZ','600001.SH','600002.SS']
    days = pd.date_range('2020-01-01',periods=4)
    ok,s = data.before(dict(SZ={days[0]:{'000001'}},SH={days[1]:{'600001','600002'}}),days,names)
    assert not ok[0].any() and ok[1].tolist()==[True,False,False] and ok[2].all()
    assert np.isnat(s[1,1]) and s[2,1]==days[1].to_datetime64()
    with pytest.raises(ValueError):
        data.before({},days[::-1],names)


def test_liquidity_denominator_is_decision_time_universe():
    a = np.array([[1.,2.,3.,4.,5.,6.,np.nan,0.,-1.]])
    eligible = np.ones_like(a,bool)
    allow = eligible.copy()
    allow[0,5] = False
    result = data.liquid(eligible,a,allow)
    assert np.flatnonzero(result).tolist()==[3,4]
    eligible[0,0] = False
    assert np.flatnonzero(data.liquid(eligible,a,allow)).tolist()==[4]


def test_maturity_uses_last_publication_and_after_close():
    t = pd.Timestamp('2021-01-01',tz=data.ZONE)
    q = pd.DataFrame(dict(date=[t,t],decision_at=[t,t],entry_at=[t+pd.Timedelta(days=3)]*2,
        exit_at=[t+pd.Timedelta(days=10)]*2,borrow_days=[7.,7.],
        label_available_at=[t+pd.Timedelta(days=10),t+pd.Timedelta(days=11)]))
    assert data.clock(q).ready.iloc[0]==t+pd.Timedelta(days=11)
    q.label_available_at = q.exit_at
    assert data.clock(q).ready.iloc[0]==t+pd.Timedelta(days=10,hours=18)
    assert set(data.TAPE).isdisjoint({'score_long','score_short','encoder_score','rank','allocation'})
