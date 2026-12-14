from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import liquid_legs
import root_flow as flow


def example():
    p6 = ['id'+str(i) for i in range(10)]
    d = pd.bdate_range(end='2026-11-27',periods=282).strftime('%Y-%m-%d').tolist()
    x = np.random.default_rng(991).integers(5,50,(20,10)).astype(float)
    x[10:,0:2] = np.nan
    return p6,d,dict(symbols=p6[::-1],sessions=d[-20:],amount=x)


def test_independent_ranking_is_causal_and_does_not_mutate_data():
    p6,d,v = example()
    ref = pd.DataFrame(v['amount'].copy(),columns=v['symbols'],index=pd.DatetimeIndex(v['sessions']))
    ref.loc[pd.Timestamp('2026-12-01')] = 1.e8
    w,a = liquid_legs.dollars(ref,pd.Timestamp(d[-1]),p6)
    weights,rows = flow.turnover(v,p6,d)
    assert weights==w and {r['symbol']:r['median'] for r in rows}==a
    assert sum(u==.12 for u in w.values())==5
    assert np.isnan(v['amount'][10:,0:2]).all()
    v['amount'][:] = 3.
    _,q = flow.turnover(v,p6,d)
    assert [r['symbol'] for r in q]==sorted(p6)


@pytest.mark.parametrize('field',['extra','symbols','sessions','size','negative','infinite','text','duplicate'])
def test_bad_turnover_is_rejected(field):
    p6,d,v = example()
    if field=='extra':
        v['weights'] = {}
    if field=='symbols':
        v['symbols'][0] = 'unknown'
    if field=='duplicate':
        v['symbols'][0] = v['symbols'][1]
    if field=='sessions':
        v['sessions'][-1] = '2026-11-30'
    if field=='size':
        v['amount'] = v['amount'].T
    if field=='negative':
        v['amount'][0,9] = -1
    if field=='infinite':
        v['amount'][0,0] = np.inf
    if field=='text':
        v['amount'] = np.full((20,10),'0')
    with pytest.raises(ValueError):
        flow.turnover(v,p6,d)


def test_no_implicit_eligibility_or_synthetic_weights():
    q = dict(version='flow/1',market=dict(date='2018-01-05',active=False),through=None,features=None)
    assert flow.run(q,None,None,{},0.)['cash']==1.
    for y in (dict(q,score=1.),dict(q,through='2018-01-05'),dict(q,version='pair/1')):
        with pytest.raises(ValueError):
            flow.run(y,None,None,{},1.)
