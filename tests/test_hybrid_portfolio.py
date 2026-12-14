"""Synthetic account, timing and sizing invariants. No model, data or worker directories needed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import hybrid_portfolio as book
import hybrid_trial as trial
import render_improvement_view as view
import run_additive_weights as add
import run_december_book as december
import run_market_state as state
import run_mean_policy as mean
import run_net_hedge as hedge


def example():
    days = pd.date_range('2025-01-03',periods=4,freq='W-FRI',name='date')
    entry = (days+pd.Timedelta(days=3,hours=9,minutes=30)).tz_localize('Asia/Shanghai')
    frame = pd.DataFrame(dict(date=days,entry_at=entry,exit_at=entry+pd.Timedelta(days=7),
        decision_at=days.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=18),symbol='A',borrow_days=7,
        long_entry=True,short_entry=True,short_ok=True,long_close=False,short_close=False,
        long_r=[.1,-.03,np.nan,-.01],short_r=[.1,-.03,np.nan,-.01]))
    r = pd.concat([frame[['date','symbol']].assign(side=side,equal=1.,tail=1.) for side in [1,-1]])
    active = pd.Series(True,index=days)
    return frame,r,active


@pytest.mark.parametrize('fee,rate',book.COSTS)
def test_long_short_are_distinct_and_rebalanced_after_drift(fee,rate):
    raw,r,active = example()
    tape = book.Tape(raw,active.index)
    a = book.decision('MIX',active,[.5,0.,1.,.6])
    orders = book.orders(r,a)
    dense = tape.dense(orders)
    assert dense.shape==(4,2,1)
    got = tape.replay(dense,fee,rate)
    book.assert_same(got,december.manual(orders,raw,fee,rate))
    assert got.gross_ret.iloc[0]==0.
    assert got.net.iloc[0]==pytest.approx(-.5*rate*7/365-fee/1e4)
    assert got.gross_ret.iloc[1]==pytest.approx(.03)
    assert got.turnover.iloc[2]==pytest.approx(1.+.97/(1+got.net.iloc[1]))
    assert got.missing.tolist()==[0,0,1,0]
    stress = tape.replay(dense,fee,rate,penalty=.2)
    assert stress.net.iloc[2]==pytest.approx(got.net.iloc[2]-.2)
    assert stress.turnover.iloc[3]!=got.turnover.iloc[3]


def test_no_fill_and_cash_keep_costs_of_positions_closed():
    raw,r,active = example()
    raw.loc[1,'short_entry'] = False
    active.iloc[3] = False
    a = book.decision('A',active,[1.,0.,0.,1.])
    tape = book.Tape(raw,active.index)
    target = tape.dense(book.orders(r,a))
    w = tape.replay(target,10,.0835)
    assert w.short_w.tolist()==[0,0,1,0]
    assert w.borrow_cost.iloc[1]==0. and w.net.iloc[1]<0
    assert w.net.iloc[3]<0. and w.gross_ret.iloc[3]==0.
    s = tape.replay(target,10,.0835,penalty=.2)
    assert s.net.iloc[2]==pytest.approx(w.net.iloc[2]-.2)


def test_bad_events_and_future_information_halt_settlement():
    raw,r,active = example()
    orders = book.orders(r,book.decision('A',active,.5))
    tape = book.Tape(raw,active.index)
    with pytest.raises(AssertionError):
        tape.dense(pd.concat([orders,orders[:1]]))
    with pytest.raises(AssertionError):
        tape.dense(orders.assign(target=.51))
    with pytest.raises(AssertionError):
        book.Tape(raw.assign(short_ok=False),active.index).dense(orders)
    with pytest.raises(AssertionError):
        book.Tape(raw.assign(decision_at=raw.entry_at),active.index)
    with pytest.raises(AssertionError):
        book.Tape(raw.assign(exit_at=raw.exit_at+pd.Timedelta(days=1)),active.index)


def test_nav_drawdown_counts_loss_at_first_observation():
    raw,_,active = example()
    tape = book.Tape(raw,active.index)
    w = tape.replay(np.zeros((4,2,1)),10,.0835).assign(net=[-.10,.10,.30,-.04],net_missing20=0.)
    score = book.metrics(w)
    assert score['dd']==pytest.approx(.1)
    assert score['cagr']==pytest.approx((.9*1.1*1.3*.96)**(365.2425/28)-1)
    assert score['bp']==pytest.approx(650.)
    i = book.blocks(153)
    assert i.shape==(5000,153)
    np.testing.assert_array_equal((i[:,1:8]-i[:,:7])%153,1)
    np.testing.assert_array_equal(i,book.blocks(153))


def test_validity_gate_rejects_fee_tie_and_period_losing():
    results = {}
    for f,_ in book.COSTS:
        results['BASE',f,'all'] = dict(cagr=.2,sharpe=1.,bp=30,dd=.1)
        results['k',f,'all'] = dict(cagr=.22,sharpe=1.3,bp=31,dd=.09)
        for period in ['early','2020']:
            results['k',f,period] = dict(delta=.1)
    assert trial.valid(results,'k')
    results['k',30,'2020']['delta'] = 0.
    assert not trial.valid(results,'k')
    results['k',30,'2020']['delta'] = .1
    results['k',10,'all']['dd'] = .1
    assert not trial.valid(results,'k')


def test_additive_windows_use_no_future_even_on_holidays():
    dates = pd.date_range('2010-01-01',periods=40,freq='B')
    day = pd.DatetimeIndex([dates[-6]+pd.Timedelta(hours=5)])
    x = np.full((40,20,7),1.,np.float32)
    x[-5:] = 30.
    x[-6,0,-1] = 0.
    x[3:12,1:3,-1] = 0.
    x[3,4,0] = -4.
    pack = dict(dates=dates,names=np.arange(20),x=x)
    windows = add.windows(pack,day,np.arange(20))
    assert windows.shape==(1,20,32,7)
    assert windows.max()==1.
    feat,valid = add.features(windows)
    assert feat.shape==(1,20,36)
    assert not valid[0,:3].any() and valid[0,3:].all()
    assert feat[0,4,24]==pytest.approx(11/16)
    assert feat[0,4,30]==pytest.approx(19/16)
    with pytest.raises(AssertionError):
        add.windows(pack,dates[:1],np.arange(20))


def test_additive_coefficients_are_order_invariant_and_explainable():
    rng = np.random.default_rng(1234)
    f = rng.normal(size=(23,20,36))
    seen = np.ones((23,20),bool)
    seen[:,1] = False
    y = .03*f[:,:,4]
    y[0,1:8] = np.nan
    y[1,6] = np.nan
    fit = add.solve(f,seen,y,'REAL')
    assert fit['days']==22 and fit['samples']==417
    pred,parts,w = add.explain(f,seen,fit)
    assert np.allclose(w.sum(1),1.) and np.allclose(w[:,1],.05)
    assert np.allclose(parts.sum(-1),pred) and np.allclose(pred.sum(1),0.)
    assert np.corrcoef(y[2:].ravel(),pred[2:].ravel())[0,1]>.85
    r = add.solve(f[:,::-1],seen[:,::-1],y[:,::-1],'REAL')
    np.testing.assert_allclose(list(r['coefficients'].values()),list(fit['coefficients'].values()),atol=1e-12)
    flat = add.explain(f,np.zeros_like(seen),fit)[-1]
    np.testing.assert_allclose(flat,.05,atol=1e-12)


def test_year_sensitive_optimizer_finds_interior_cost_kink_or_endpoint():
    a,b = np.array([-.3,.3]),np.array([1.,-1.])
    share,_ = mean.choose(.001,0.,a,b,False)
    assert share==pytest.approx(.3)
    share,_ = mean.choose(.016,.02,a,b,False)
    assert share==pytest.approx(.75)
    for gap in [-.01,.01]:
        opt,val = mean.choose(gap,.016,a,b,True)
        assert opt==float(gap>0)
        assert mean.choose(gap,.016,a,b,False)[1]>=val
    assert mean.choose(0.,.02,np.zeros(1),np.zeros(1),False)[0]==.5


def test_estimates_are_additive_and_sensitive_to_order_only_when_misaligned():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(38,774))
    x[:,11] = 0.
    kept = x.std(0)>0.
    m = dict(keep=kept.tolist(),center=x[:,kept].mean(0).tolist(),scale=x[:,kept].std(0).tolist(),
             MEAN=[.003,np.full(kept.sum(),.0001).tolist()])
    price,parts = mean.decompose(x,m)
    assert parts.shape==(38,6)
    np.testing.assert_allclose(price,parts.sum(1)+.003,atol=1e-12)
    df = pd.DataFrame(x[:,:12])
    y = x[:,1]*.01
    ridge = state.solve(df,y,.01)
    pred,attr = state.predict(df,ridge)
    assert np.corrcoef(pred,y)[0,1]>.9
    assert (attr[11]==0).all()
    with pytest.raises(AssertionError):
        state.predict(df[df.columns[::-1]],ridge)


def test_robust_hedge_blocks_one_sided_opinions_and_respects_budget():
    _,r,active = example()
    indicator = pd.DataFrame(dict(active=True,old_sign=1.,fast=[-.2,.1,-.2,-.01],
        slow=[-.1,-.3,.02,-.01],risk=[.01,.01,.01,.025]),index=active.index)
    v = hedge.solve(r,indicator,'BOUND')
    np.testing.assert_allclose(v.hedge,[.25,0,0,.04])
    assert v.turn.iloc[0]==pytest.approx(1.)
    assert v.turn.iloc[1]==pytest.approx(.5)
    assert v.turn.iloc[-1]==pytest.approx(.08)
    np.testing.assert_allclose(v.benefit,v.adverse_gain-v.fee-v.risk)
    assert hedge.solve(r,indicator,'COSTLESS').hedge.iloc[-1]>.04
    assert hedge.solve(r,indicator,'RISKLESS').hedge.iloc[-1]==.25
    indicator.iloc[3,1:] = 0.
    with pytest.raises(AssertionError):
        hedge.solve(r,indicator,'BOUND')
    indicator.loc[active.index[-1],'old_sign'] = -1.
    pd.testing.assert_frame_equal(v.iloc[:3],hedge.solve(r,indicator,'BOUND').iloc[:3])


def test_comparison_requires_both_fees_and_preserves_short_windows():
    def record(name,delta):
        return dict(name=name,n=295,v={f:dict(cagr=.4+delta,bp=55+delta,sharpe=1.4+delta,dd=.19-delta)
                                       for f in ['10','30']})
    base,other = record('base',0.),record('other',.02)
    assert view.dominance(other,base)
    other['v']['30']['dd'] = .2
    assert not view.dominance(other,base)
    other['v']['30']['dd'] = None
    assert view.dominance(other,base) is None
    assert view.dominance(record('short',.02)|dict(n=1),base) is None
    raw,r,active = example()
    t = book.Tape(raw,active.index)
    w = t.replay(t.dense(book.orders(r,book.decision('A',active,.65))),10,.0835)
    calendars = {}
    metric = view.ledger(w,4,{},calendars)
    assert metric.get('cagr') is None and metric.get('sharpe') is None
    assert metric['compound']==pytest.approx((1+w.net).prod()-1)
    with pytest.raises(AssertionError):
        view.ledger(w.assign(date=w.date+pd.Timedelta(days=2)),4,{},calendars)
    with pytest.raises(AssertionError):
        view.ledger(w.assign(trading_cost=0.),4,{},calendars)

