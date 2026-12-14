from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import paired_head_audit as audit


def test_majority_and_raw_margin_can_disagree():
    z = np.ones((39,4))
    z[:4,0] = -88.
    z[:22,1] = 0.
    z[:,2] = 0.
    v = audit.fields(z)
    np.testing.assert_array_equal(v['MEAN'][1],[0.,1.,0.,1.])
    np.testing.assert_array_equal(v['MAJ'][1],[1.,0.,0.,1.])
    np.testing.assert_allclose(v['SHARE'][1],[35./39.,17./39.,0.,1.])
    for a in [z[1:],z*np.nan]:
        with pytest.raises(ValueError):
            audit.fields(a)


def test_tolerance_must_hold_for_identical_pairs_at_both_costs():
    base = {k:-v for k,v in audit.LIMITS.items()}
    data = pd.DataFrame([dict(**base,changes=1,init=i,weeks=n,fee=f,within=True)
                         for i in range(1,40) for n in (153,255,295) for f in (10,30)])
    assert audit.aggregate(data)['stable']
    data.loc[data.init<=13,['sharpe','within']] = [-.031,False]
    assert len(audit.aggregate(data)['all_windows'])==26 and audit.aggregate(data)['stable']
    mask = (data.init==38)&data.fee.eq(30)&data.weeks.eq(295)
    data.loc[mask,['mark_saved_pp','within']] = [-1.5,False]
    assert not audit.aggregate(data)['stable']


def test_paired_path_includes_initial_cash_and_real_elapsed_time():
    days = pd.date_range('2021-01-01',periods=3,freq='W-FRI')
    clock = pd.date_range('2021-01-04',periods=6)
    path = pd.DataFrame(dict(date=[days[0],days[0],days[1],days[1],days[2],days[2]],
             time=clock,node=['start','week','close','week','close','week'],nav=[1.,1.,.91,1.1,1.05,1.045]))
    week = pd.DataFrame(dict(date=days,borrow_days=7.))
    tape = type('Tape',(),dict(dates=days))
    y = np.array([0.,.1,-.05])
    stats = audit.measure(tape,path,week,y,2)
    assert stats['dd']==0 and stats['mark']==pytest.approx(.09)
    assert stats['cagr']==pytest.approx(1.1**(365.2425/14.)-1.)
    stats = audit.measure(tape,path,week,y,3)
    assert stats['dd']==pytest.approx(.05)
