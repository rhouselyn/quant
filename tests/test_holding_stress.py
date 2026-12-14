"""Decision clock, sign, imputed returns, and cash fallback for risk budgets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from holding_stress import Scenarios, decisions


def data():
    dates = pd.bdate_range('2015-01-05',periods=300)
    panel = pd.DataFrame(1.,index=dates,columns=['x'+str(i) for i in range(102)])
    panel.loc[dates[281]:,'x0'] = .9
    panel.loc[dates[281]:,'x1'] = .8
    day = dates[281]
    r = pd.DataFrame(dict(date=[day,day],side=[1,-1],symbol=['x0','x1'],tail=[1.,1.],REAL=[1.,1.]))
    return panel,day,r


def test_horizon_and_sign():
    panel,d,g = data()
    s = Scenarios(panel)
    a,_,end = s.stress(d,g.iloc[:1],'tail')
    b,_,_ = s.stress(d,g.iloc[1:],'tail')
    assert a.shape==b.shape==(272,5) and end==282
    np.testing.assert_allclose(a[-1],.1)
    np.testing.assert_allclose(b[-1],-.2)
    assert (a[:-1]==0.).all()
    assert s.label(end,95)==(panel.index[280],d)
    assert s.label(end,99)==(panel.index[276],d)


def test_missing_returns_use_only_observed_same_horizon():
    panel,d,g = data()
    panel.loc[d,'x0'] = np.nan
    s = Scenarios(panel)
    a,missing,_ = s.stress(d,g.iloc[:1],'tail')
    assert missing==pytest.approx(1/272)
    assert (a[-1]==0.).all()


def test_decisions_ignore_later_prices_and_solve_both_policies():
    panel,d,r = data()
    flag = pd.Series([True],index=[d])
    data1 = decisions(r,flag,flag,flag.astype(float)*.2,panel.loc[:d],['COVER','CASH','BOUND_COVER'],True)
    panel.loc[panel.index>d] = 10.
    data2 = decisions(r,flag,flag,flag.astype(float)*.2,panel,['COVER','CASH','BOUND_COVER'])
    pd.testing.assert_frame_equal(data1,data2,check_exact=True)
    assert data1.opposite.tolist()==pytest.approx([1/3,0.,1/3])
    assert data1.cash.tolist()==pytest.approx([0.,1.,0.])
