from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_week as w
import root_session
import run_day_root as runner


def example():
    names = [f'{s:06}.SZ' for s in range(580)]
    d = pd.Timestamp('2023-05-05')
    index = pd.Series(np.exp(np.arange(81)*.02),pd.date_range(end=d,periods=81,freq='W-FRI'))
    days = pd.bdate_range(end=d,periods=282)
    prices = pd.DataFrame(np.exp(.001*np.arange(282))[:,None]*np.ones((1,580)),index=days,columns=names)
    panel = dict(b0=dict.fromkeys(names[:20],.05),p6=names[-10:],t2=names[-10:])
    a = dict(symbols=names,date=str(d.date()),quarter='2023Q1',latest='2023-03-31',
             rz=[k[:6] for k in names],baskets=panel,through=str(d.date()),session=str(d.date()),
             start=str((d-pd.Timedelta(weeks=39)).date()),industries=[0]*580)
    observations = {s:(np.zeros((580,128),np.float32),np.arange(580,dtype=np.float32)) for s in w.S}
    obs = (a,np.ones((40,580,30),np.float32),np.ones(6,np.float32),np.ones(580,bool),index,prices)
    return obs,observations


def test_single_week_session_horizon_and_prices(tmp_path):
    obs,heads = example()
    path = tmp_path/'only_one_week.npz'
    runner.export(path,obs)
    one = w.case(obs,heads)
    assert one==w.case(w.load(path),heads)
    z = one['features']['symbols']
    assert z[:2]==['000579.SZ','000578.SZ'] and z[-10]=='000000.SZ'
    assert one['market']['trend']==pytest.approx(.04)
    assert len(one['shock']['sessions'])==272
    np.testing.assert_allclose(one['shock']['long'],-np.expm1(.001),atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(one['shock']['short'],np.expm1(.001),atol=1.e-12,rtol=0.)
    # A price missing for more than 5 dates must fall back to cross-sectional returns.
    obs[-1].iloc[-9:,0] = np.nan
    assert w.case(obs,heads)['shock']['long'][-1]==pytest.approx(-np.expm1(.001))


def test_reject_future_and_multiweek_inputs(tmp_path):
    obs,heads = example()
    day = pd.Timestamp(obs[0]['date'])
    with pytest.raises(ValueError):
        w.trend(obs[-2],day-pd.Timedelta(days=1))
    with pytest.raises(ValueError):
        w.case((dict(obs[0],latest=str(day.date())),*obs[1:]),heads)
    with pytest.raises(ValueError):
        w.shocks(obs[-1].set_axis(obs[-1].index+pd.Timedelta(days=1)),dict(obs[0]['baskets'],date=str(day.date())))
    with pytest.raises(ValueError):
        w.forward(None,obs[1][None],obs[2],obs[3])
    with pytest.raises(ValueError):
        root_session.inputs(tmp_path,'2026-12-04')
    with pytest.raises(ValueError):
        root_session.inputs(tmp_path,'2026-12-11')


def test_account_identity_is_not_inferred_from_sign():
    q = dict(active=True,targets=dict(SPLIT=[dict(weight=.5,symbol='ABC',side=1),dict(weight=.5,symbol='DEF',side=-1)]),
             facts=dict(protect=dict(SPLIT=.5)))
    ref = {('ABC',1):.5,('DEF',-1):.5}
    assert runner.targeted('SPLIT','2019-09-27',q,q,ref)['identical']
    assert not runner.targeted('SPLIT','2019-09-27',q,q,{('ABC',1):.5,('DEF',1):.5})['identical']
    assert not runner.targeted('SPLIT','2019-09-27',q,q,{('ABC',1):.4,('DEF',-1):.6})['identical']
