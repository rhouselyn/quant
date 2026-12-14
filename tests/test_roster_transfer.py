from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import roster_transfer as rt


def test_tokens_never_resolve_an_ambiguous_key_using_outcomes():
    panel = np.arange(110,dtype='f4').reshape(55,2)
    ix = np.arange(50)[::-1]
    x = np.column_stack((panel[ix],np.repeat([1.,-1.],[40,10])))
    np.testing.assert_array_equal(rt.ids(panel,x),ix)
    panel[-1] = panel[8]
    with pytest.raises(ValueError):
        rt.ids(panel,x)


def test_unknown_prices_do_not_change_membership_or_denominators():
    valid = np.ones(50,bool)
    valid[[3,41]] = False
    y = np.log1p(np.full(50,.02))
    ans,count = rt.proxy(y,valid)
    np.testing.assert_allclose(ans,.02*(39./40.+9./10.)+.08/52)
    assert count==2
    prices = pd.DataFrame(dict(long_entry=valid,short_entry=True,short_ok=valid,long_r=.02,short_r=.01))
    obs = rt.reprice(list(range(50)),prices,.12,8.)
    assert obs['no_short']==1 and obs['long_fill']==39 and obs['short_fill']==9
    np.testing.assert_allclose(obs['old_exec'],.02*39./40.+.9*(.01+.12*8/365.))


def test_components_use_signed_short_and_charge_trading_on_cash():
    long,short,d,p,l,s,b,t = np.array([
        [.03,-.01,1.,.6,.95,1.,.002,-.001],
        [-.03,.01,0.,.6,1.,.9,.003,.002],[0,0,0,0,0,0,0,-.001]]).T
    for m in (-.5,.0,.7):
        record = rt.components(d,p,m,long,short,l,s,b,t)
        np.testing.assert_allclose(record['net'],(d-p)*(long-short+b)+t)
        assert record['net'][-1]==-.001


def test_no_empty_class_invents_a_rate():
    a = rt.accuracy([.4,.2],[1.,.1],.53)
    assert a['balanced'] is None and a['correct_short'] is None
    b = rt.accuracy([0.,.2,.3],[-1.,.3,-.5],.5)
    assert b['balanced']==.75 and b['short']==1 and b['hit']==2/3
    assert b['brier_half']==.25 and b['loss_half']==np.log(2.)
    assert np.array_equal(rt.blocks(153,8),rt.blocks(153,8))
