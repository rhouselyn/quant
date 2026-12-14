from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from risk_attribution import omissions, growth_limits


def test_omission_preserves_values_and_difference():
    dates = pd.date_range('2021-11-05',periods=18,freq='W-FRI')
    w,paths = [],{}
    for name,adj in [('BASE',0.),('TREND',.001)]:
        ret = np.where(np.arange(len(dates))%2==0,.01,-.005)+adj
        w.append(pd.DataFrame(dict(date=dates,arm=name,fee=10,net=ret,entry_at=dates,
                                   exit_at=dates+pd.Timedelta(days=7))))
        paths[name] = pd.DataFrame(dict(date=dates,node='week',nav=np.cumprod(1.+ret)))
    a = omissions(pd.concat(w,ignore_index=True),paths,10,len(dates))
    assert set(a.removed)=={0,2021,2022}
    for _,group in a.groupby('removed'):
        base,alt = group.iloc[0],group.iloc[1]
        assert alt.delta_bp==pytest.approx(10.)
        assert alt.delta_bp==pytest.approx(alt.bp-base.bp)
        assert alt.delta_sharpe==pytest.approx(alt.sharpe-base.sharpe)
        assert alt.mark_saved_pp==pytest.approx(alt.dd_saved_pp)
        assert alt.annual_pp==pytest.approx(100.*(alt.cagr-base.cagr))
        assert base.delta_bp==base.delta_sharpe==0.


def test_growth_limit_zero_and_positive_roots():
    class Price:
        @staticmethod
        def price(fee):
            return np.array([.01,.01,.012,.012])[:,None]-(fee[None,:]-10)/10000.
    target = np.full(4,.01)
    out = growth_limits(Price(),10,target,[2,4])
    assert out[2]==0. and 9.9<out[4]<10.
    assert growth_limits(Price(),10,np.zeros(4),[4])[4] is None
