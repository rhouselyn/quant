from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import sleeve_matrix as m


def test_constant_side_is_specific_to_each_direction():
    active = np.array([False,True,True,True])
    signs = np.array([[False,True,False,True],[False,True,True,True],[False,False,False,False]])
    h = np.array([[0.,.25,.12,.15],[0.,.06,.18,.12],[0.,.03,.02,.01]])
    expected = np.array([[0.,.2,.12,.2],[0.,.12,.12,.12],[0.,.02,.02,.02]])
    np.testing.assert_allclose(m.match(h,signs,active),expected,rtol=0.,atol=1.e-15)


def test_distinct_positions_and_two_pricing_algorithms():
    d = pd.date_range('2019-01-04',periods=4,freq='W-FRI')
    day = pd.date_range('2019-01-07',periods=21,freq='B')
    start = day[::5].tz_localize('Asia/Shanghai')+pd.Timedelta(hours=9,minutes=30)
    op = np.arange(len(day),dtype=float)[:,None]*np.array([.4,-.15,.05])+12.
    close = op*1.02
    close[7,1] = np.nan
    bounds = np.arange(0,21,5)
    records,roster = [],[]
    for i,date in enumerate(d):
        for j,s in enumerate(['a','b','c']):
            ret = op[(i+1)*5,j]/op[i*5,j]-1.
            records.append(dict(date=date,symbol=s,entry_at=start[i],exit_at=start[i+1],borrow_days=7.,
                        decision_at=start[i]-pd.Timedelta(days=2),long_entry=True,short_entry=i!=2,
                        long_close=False,short_close=False,short_ok=True,long_r=ret,short_r=ret))
        if i:
            roster.extend([(date,'a',1,.5,.7),(date,'b',1,.5,.3),(date,'b',-1,1.,.9),(date,'c',-1,0.,.1)])
    universe = pd.DataFrame(roster,columns=['date','symbol','side','original','adjusted'])
    signs = np.repeat(np.array([[False,True,False,False],[False,False,True,True]]),39,axis=0)
    active = np.array([False,True,True,True])
    events = {(k,u):np.array([0.,.25,.08,.12])*(1. if u else .5) for k in m.GUARDS for u in (True,False)}
    targets = m.plans(signs,active,events)
    tape = m.book.Tape(pd.DataFrame(records),d)
    quotes = day,bounds,op,close
    charges = {f:m.price(tape,targets,universe,quotes,f,r) for f,r in m.book.COSTS}
    verify = m.individual(tape,targets,universe,quotes,charges)
    assert verify['net']<1.e-12 and verify['joint']<1.e-12 and verify['cases']==96
    assert np.array_equal(charges[10][0][:,:,0],np.zeros((12,78)))
