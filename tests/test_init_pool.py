from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import init_pool as p


def test_percentile_with_ties():
    np.testing.assert_array_equal(p.weights(np.empty((0,39))),np.full(39,1/39))
    x = np.r_[np.ones(13)*-.1,np.zeros(13),np.ones(13)*.1]
    np.testing.assert_allclose(p.weights(x[None,:])*39,np.repeat([2/3,1.,4/3],13),atol=1.e-15)
    with pytest.raises(ValueError):
        p.weights(np.full((1,39),np.nan))


@pytest.mark.parametrize('rule',tuple(p.WINDOWS))
def test_never_uses_maturity_at_decision_or_after(rule):
    dates = pd.date_range('2019-01-04',periods=32,freq='W-FRI')
    times = dates.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=18)
    d = pd.DataFrame(dict(decision=times,ready=times+pd.Timedelta(weeks=2),active=dates>dates[2]),index=dates)
    f = np.tile(np.linspace(0.,.02,39),(len(d),1))
    s = np.tile(np.linspace(.02,.98,39),(len(d),1))
    ref = p.allocate(d,f,s,rule,17)
    f[15:] = -f[15:]
    other = p.allocate(d,f,s,rule,17)
    pd.testing.assert_series_equal(ref.iloc[0],other.iloc[0],check_exact=True)
    assert ref.effective.between(26.,39.0001).all()
    if rule=='POOL39':
        np.testing.assert_allclose(ref.long_target,.5)
    else:
        assert ref.long_target.min()>.5
        assert (pd.to_datetime(ref.through)<ref.decision).all()
