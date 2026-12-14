"""Verify short recombination, gated comparisons, and cost attribution without market data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_joint_budget as joint


@pytest.mark.parametrize('n',range(11))
def test_active_share_and_unmasked_exposure(n):
    def frame(offset):
        long = [(d,1,s,.05,.05) for d in [0,1,2] for s in range(20)]
        short = [(d,-1,s,.1,.1) for d in [1,2] for s in range(offset,10+offset)]
        return pd.DataFrame(long+short,columns=['date','side','symbol','equal','tail'])
    x,y,z = joint.combine(frame(0),frame(n))
    assert z.k.tolist()==[n,n]
    for r,amount in [(x,min(.1,.05*n)),(y,.05*n)]:
        assert r.groupby('date').size().tolist()==[20,30+n,30+n]
        each = r[(r.side==-1)&(r.symbol>=10)]
        assert each['tail'].sum()==pytest.approx(2*amount)
        assert r['tail'].max()<=.1+1e-15
        assert r.loc[r.side==1,'tail'].eq(.05).all()
        share = joint.target(np.array([0.,1.,0.]),np.array([0.,.25,.25]))
        r['date'] = pd.to_datetime(r.date,unit='D')
        alloc = joint.book.decision('a',pd.Series([False,True,True],index=r.date.unique()),share,'tail')
        a = joint.book.orders(r,alloc)
        np.testing.assert_allclose(a[a.side==-1].groupby('date').target.sum(),[.25,.75])


def test_gate_fails_one_cost_and_small_reduction_is_not_material():
    values,marks = [],[]
    for fee in (10,30):
        for period in ('all','early','2020'):
            for arm in ('BASE','X'):
                v = int(arm=='X')
                key = dict(fee=fee,period=period,arm=arm)
                values.append(dict(**key,delta=v,bp=v,cagr=v,sharpe=v,dd=1.-.05*v))
                marks.append(dict(**key,stress=False,dd=.5-.002*v))
    results = dict(metrics=values,paths=marks)
    for phase in ('validation','test'):
        gate = joint.gate(phase,'X',results)
        assert gate['passed'] and not gate['material']
    values[-1]['delta'] = -1.
    assert not joint.gate('validation','X',results)['passed']
    assert joint.gate('test','X',results)['passed']
    marks[-3]['dd'] = .6
    assert not joint.gate('test','X',results)['passed']


def test_cost_decomposition():
    signals = pd.DataFrame(dict(date=range(30),old_long=[True,False]*15,active=True))
    a = signals[['date']].assign(fee=10,turnover=1.,long_w=.5,short_w=.5)
    ref = a.assign(arm='B',net=0.,gross_ret=.002,trading_cost=.001,borrow_cost=.001)
    arm = a.assign(arm='C',net=.001,gross_ret=.0021,trading_cost=.0009,borrow_cost=.0002)
    result,long,short = joint.attribution(pd.concat([arm,ref]),signals,[('C','B')])
    assert result['gross']==pytest.approx(1.)
    assert result['trading']==pytest.approx(1.)
    assert result['borrow']==pytest.approx(8.)
    assert long['contribution']+short['contribution']==pytest.approx(10.)
