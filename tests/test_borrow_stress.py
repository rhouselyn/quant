from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_borrow_stress as study
from borrow_sensitivity import constrained,compare,FRACTIONS


def test_short_constraint_does_not_reinvest_or_remove_unrelated_longs():
    dates = pd.date_range('2021-01-08',periods=4,freq='W-FRI')
    entry = (dates+pd.Timedelta(days=3,hours=9,minutes=30)).tz_localize('Asia/Shanghai')
    raw = pd.DataFrame(dict(date=dates,symbol='A',decision_at=dates.tz_localize('Asia/Shanghai'),
             entry_at=entry,exit_at=entry+pd.Timedelta(days=7),borrow_days=7.,
             long_entry=True,short_entry=[True,False,True,True],
             long_close=False,short_close=False,short_ok=True,
             long_r=[-.01,.1,np.nan,.07],short_r=[-.01,.1,np.nan,.07]))
    g = pd.DataFrame([dict(date=d,symbol='A',side=k,target=v)
                      for d in dates[1:] for k,v in ((1,.3),(-1,.7))])
    t = study.book.Tape(raw,dates)
    for pct in FRACTIONS:
        q = constrained(g,pct)
        assert q[q.side==1].target.eq(.3).all()
        z = t.replay(t.dense(q),30,.12)
        assert study.book.assert_same(z,study.sparse(q,t.raw,30,.12))<1.e-12
        np.testing.assert_allclose(z.short_w,[0.,0.,.7*pct/100.,.7*pct/100.])
        assert z.net.iloc[0]==0.
    with pytest.raises(ValueError):
        constrained(g,12)
    assert g[g.side==-1].target.eq(.7).all()


def test_robust_claim_needs_same_advantage_across_periods_fees_and_capacity():
    rows = [dict(n=n,arm=k,fee=f,percent=p,sharpe=float(k!='BASE'),cagr=.5,
                 dd=.2 if k=='BASE' else .19,mark=.25 if k=='BASE' else .22,bp=110.)
            for n in (153,295,302) for f in (10,30) for p in FRACTIONS for k in ('X','BASE')]
    assert compare(rows)['X']['risk'] and not compare(rows)['X']['full']
    row = next(d for d in rows if (d['n'],d['arm'],d['fee'],d['percent'])==(295,'X',30,0))
    row['mark']=.24
    assert not compare(rows)['X']['risk']
