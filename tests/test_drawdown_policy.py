"""Closed-form cases for the linear allocation and daily risk paths. No research data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import drawdown_policy as lp
import run_daily_marks as mark


def fixture(n):
    return pd.DataFrame(dict(long=np.repeat(.01,n),short=np.repeat(-.01,n),l=np.ones(n),s=np.ones(n)))


def test_fractional_tail_and_cash_peak():
    np.testing.assert_allclose(lp.drawdown([-.1,.15,-.08,-.1,.24]),[.1,0,.08,.18,0])
    assert lp.expected_shortfall(np.arange(15))==pytest.approx((14+.5*13)/1.5)
    assert lp.expected_shortfall([1,2,3],1.)==2.


def test_portfolio_turnover_matches_separate_signed_holdings():
    rng = np.random.default_rng(7)
    old = {}
    s = rng.random(60)
    reference,overlap = [],[]
    for share in s:
        target,counts = {},[]
        for sign,n,mass in ((1,20,share),(-1,10,1-share)):
            chosen = [(sign,k) for k in rng.choice(24,n,replace=False)]
            counts.append(len(set(chosen)&set(old))/n)
            target.update(dict.fromkeys(chosen,mass/n))
        overlap.append(counts)
        reference.append(sum(abs(old.get(k,0)-target.get(k,0)) for k in old.keys()|target.keys()))
        old = target
    np.testing.assert_allclose(lp.turnover(s,*np.array(overlap).T),reference,rtol=0,atol=1e-13)


@pytest.mark.parametrize('risk,fee',[(0.,0.),(1.,.003)])
def test_dominant_asset_with_no_signal(risk,fee):
    book = fixture(40)
    data = pd.DataFrame(dict(constant_feature=np.ones(40)))
    model = lp.solve(data,book,.001,risk=risk,fee=fee)
    assert model['active_terms']==0
    assert model['objective']==pytest.approx(52*(.01-fee/40))
    np.testing.assert_allclose(lp.predict(data,model)[0],1.)


def test_cdar_can_avoid_a_persistent_path_loss_when_mean_alone_cannot():
    book = fixture(100)
    book['long'] = np.r_[np.full(50,-.012),np.full(50,.016)]
    book['short'] = 0.
    z = pd.DataFrame({'constant_signal':np.ones(100)})
    old = lp.solve(z,book,.001,risk=0.,fee=0.)
    protected = lp.solve(z,book,.001,risk=1.,fee=0.)
    assert old['fit']['long']==pytest.approx(1.)
    assert protected['fit']['long']==pytest.approx(0.)
    assert protected['fit']['cdar']<old['fit']['cdar']


def test_switching_signal_solution_values_and_contributions():
    x = pd.DataFrame({'indicator':np.tile([1.,-1.],30)})
    book = fixture(len(x))
    book['long'] = x.indicator*.01
    book['short'] = -book.long
    m = lp.solve(x,book,.0001)
    s,parts = lp.predict(x,m)
    assert np.allclose(parts.sum(1),s)
    np.testing.assert_allclose(s,(x.indicator+1)/2,atol=1e-10)
    assert m['fit']['turn']==pytest.approx((1+2*59)/60)
    high_cost = lp.solve(x,book,.0001,fee=.02)
    assert high_cost['fit']['turn']<.1
    assert lp.predict(pd.DataFrame({'indicator':[-100.,100.]}),m)[0].tolist()==[0.,1.]


def test_primal_objective_matches_arithmetic_paths():
    rng = np.random.default_rng(81)
    n = 319
    x = pd.DataFrame(rng.normal(size=(n,17)),columns=[f'z{k}' for k in range(17)])
    book = pd.DataFrame(rng.normal(size=(n,2))*.04,columns=['long','short'])
    book['l'],book['s'] = rng.random((2,n))
    m = lp.solve(x,book,.002)
    s,parts = lp.predict(x,m)
    assert s.between(0,1).all() and parts.shape==(n,36)
    base = lp.evaluate(np.full(n,.5),book)
    assert m['objective']+1e-8>=base['annual_minus_cdar']
    assert m['fit']['annual_minus_cdar']>=m['objective']-1e-9
    assert lp.predict(x.iloc[:91],m)[0].equals(s.iloc[:91])


def test_daily_carry_does_not_backfill_future_and_no_entry_is_flat():
    p = np.array([100.,10.,np.nan])
    q = np.array([[np.nan,11.,23.],[90.,np.nan,32.],[110.,12.,12.]])
    w = np.array([.6,.3,.1])
    d = np.array([1.,-1.,1.])
    got = mark.mark(p,q,w,d)
    np.testing.assert_allclose(got,[[-.03,2,.7],[-.09,2,.4],[0.,1,.1]],atol=1e-13)
    q[-1] *= 2
    np.testing.assert_allclose(got[:2],mark.mark(p,q,w,d)[:2],atol=1e-13)
    np.testing.assert_allclose(mark.balance(got[:,0],.001,.007,7,np.array([.5,1.5,2.5])),[-.0315,-.0925,-.0035])


def test_day_close_can_reveal_losses_hidden_in_weekly_result():
    time = pd.date_range('2025-01-02',periods=5)
    a = pd.DataFrame(dict(time=time,date=time,nav=[1.,1.1,.88,1.03,1.1]))
    d = mark.limits(a)
    assert d['dd']==pytest.approx(.2) and d['days_to_recover']==2
    assert mark.limits(a.iloc[[0,3,4]].reset_index(drop=True))['dd']==0.

