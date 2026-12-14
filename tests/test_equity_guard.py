"""Causality and exposure invariants independent of the market tape."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import equity_guard as guard


def test_strict_cutoffs_and_high_water():
    t = pd.date_range('2020-01-01',periods=6,tz='Asia/Shanghai')
    marks = pd.DataFrame(dict(time=t,nav=[1.,1.25,1.,.8,1.2,1.3],nav_missing20=[1.,1.25,.8,.7,1.2,1.3]))
    cuts = pd.Series(t,index=t.tz_localize(None))
    d = guard.state(marks,cuts)
    np.testing.assert_allclose(d.drawdown,[0.,0.,0.,.2,.36,.04])
    assert pd.isna(d.observed_at.iloc[0])
    assert guard.audit(marks,cuts,d)==len(t)
    assert d.adverse_drawdown.iloc[3]>.35
    with pytest.raises(AssertionError):
        guard.state(marks.iloc[::-1],cuts)


def test_no_lookahead_prefix():
    t = pd.date_range('2025-01-03',periods=60,tz='Asia/Shanghai')
    m = pd.DataFrame(dict(time=t,nav=np.linspace(1.,2.,60),nav_missing20=np.linspace(.9,1.8,60)))
    cut = pd.Series(t[::5]+pd.Timedelta(hours=1))
    checkpoint = guard.state(m,cut)
    for j,w in enumerate(cut):
        future = m.copy()
        future.loc[future.time>=w,'nav'] = 1.e-6
        got = guard.state(future,cut.iloc[:j+1])
        pd.testing.assert_frame_equal(got,checkpoint.iloc[:j+1],check_exact=True)


@pytest.mark.parametrize('h',[0.,.15,.25])
def test_opposite_and_cash_match(h):
    d = np.arange(0.,.8,.01)
    a = guard.exposure(d,h)
    q = a['net']
    assert np.all(np.diff(q)<=1e-15) and q[0]==1.-2*h and q[-1]==0.
    np.testing.assert_allclose(a['GUARD_main']+a['GUARD_other'],1.)
    np.testing.assert_allclose(a['RESERVE_main']-a['RESERVE_other'],q)
    assert a['RESERVE_main'][-1]==a['RESERVE_other'][-1]==0.
    assert np.all(q<=1.-2*h)
    assert (d[:20]+(1.-d[:20])*q[:20]*.1<=.20+1e-12).all()
