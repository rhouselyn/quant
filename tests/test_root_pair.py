from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_pair as pair


@pytest.mark.parametrize('l',[0.,.2,.5,.8,1.])
@pytest.mark.parametrize('p,q',[(0.,0.),(.25,.9),(1.,0.),(0.,1.),(1.,1.)])
def test_capacity_is_individual_and_direction_never_reverses(l,p,q):
    plan = [dict(symbol=name,side=side,weight=value) for name,side,value in
            [('same',1,l),('same',-1,(1.-l)/3.),('other',-1,(1.-l)*2./3.)] if value]
    limits = {'same':p,'other':q}
    out = pair.limit(plan,list(limits),limits)
    r = (p + 2*q)/3.
    assert out['long']==pytest.approx(l*r if l<.5 else l-(1.-r)*(1.-l))
    assert out['short']==pytest.approx((1.-l)*r)
    assert out['net']*(2.*l-1.)>=-1.e-12 and out['cash']+out['gross']==pytest.approx(1.)
    slots = {(v['symbol'],v['side']):v['weight'] for v in out['targets']}
    assert slots.get(('same',-1),0.)==pytest.approx((1.-l)*p/3.)
    assert slots.get(('other',-1),0.)==pytest.approx((1.-l)*q*2./3.)


@pytest.mark.parametrize('bad',[{}, {'A':2.}, {'A':-1.}, {'A':True}, {'A':np.nan}, {'A':1.,'B':0.}])
def test_rejects_missing_or_extra_credit(bad):
    with pytest.raises(ValueError):
        pair.limit([dict(symbol='A',side=-1,weight=1.)],['A'],bad)


def make_panel():
    dates = pd.bdate_range(end='2026-11-27',periods=282).strftime('%Y-%m-%d').tolist()
    names = ['id'+str(i) for i in range(580)]
    x = np.random.default_rng(811).uniform(20.,100.,(282,580))
    return dict(close=x,symbols=names,sessions=dates)


def test_forward_fill_and_fallback_match_independent_pandas():
    data = make_panel()
    z = data['close']
    z[:16,0] = np.nan
    z[20:25,1] = np.nan
    z[33:41,2] = np.nan
    z[-1,3] = np.nan
    copy = z.copy()
    days,values = pair.returns(data,'2026-11-27','2026-11-27')
    m = pd.DataFrame(z).ffill(limit=5)
    r = (m/m.shift()-1.).iloc[10:]
    expected = r.T.fillna(r.median(axis=1)).to_numpy()
    np.testing.assert_allclose(np.stack(list(values.values())),expected,atol=1.e-12,rtol=0.)
    assert len(days)==272
    np.testing.assert_array_equal(z,copy)
    with pytest.raises(ValueError,match='cutoff'):
        pair.returns(data,'2026-11-20','2026-11-27')
    z[55,25:] = z[49:55,25:] = np.nan
    with pytest.raises(ValueError,match='valid daily'):
        pair.returns(data,'2026-11-27','2026-11-27')


def test_six_rejects_second_roster_and_mismatched_symbols():
    data = make_panel()
    market = dict(date='2026-11-27',active=True,trend=0.,b0=dict.fromkeys(data['symbols'][:20],.05),
                  p6=data['symbols'][20:30])
    item = dict(version='pair/1',market=market,through='2026-11-27',features={'symbols':data['symbols'][:50]})
    case,short = pair.prepare(item,data,True)
    assert len(short)==10 and 't2' not in case['market']
    with pytest.raises(ValueError):
        pair.prepare(dict(item,market=dict(market,t2=market['p6'])),data,True)
    with pytest.raises(ValueError,match='stock not found'):
        pair.prepare(dict(item,features={'symbols':['outside']}),data,True)
    with pytest.raises(ValueError):
        pair.prepare(dict(item,shock={}),data,True)


def test_cash_is_explicit_and_no_precomputed_values_accepted():
    m = dict(date='2018-01-05',active=False)
    case = dict(version='pair/1',market=m,through=None,features=None)
    for arm in pair.RULES:
        ans = pair.run(case,None,{},arm,{})
        assert ans['targets']==[] and ans['cash']==1.
    with pytest.raises(ValueError):
        pair.run(case,make_panel(),{},'PLAIN6',1.)
    with pytest.raises(ValueError):
        pair.core.parse('{"A":1,"A":1}')
