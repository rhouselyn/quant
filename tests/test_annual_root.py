from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_annual_root as rolling


def dates():
    idx = pd.date_range('2020-12-01',periods=4,freq='7D')
    cut = pd.Timestamp('2021-01-01',tz='Asia/Shanghai')
    t = idx.tz_localize('Asia/Shanghai')
    return pd.DataFrame(dict(decision=t,exit=t+pd.Timedelta(days=8),published=t+pd.Timedelta(days=9),
              ready=[cut+pd.Timedelta(hours=h) for h in (-10,-1,0,1)],usable=[False,True,True,True],
              PROXYROLL=[0.,.1,-.1,.2],LEGROLL=[.1,.2,.3,-.4]),index=idx)


def test_exclude_equality_rejected_and_unmatured_records():
    x = dates()
    out = rolling.source(x,2021)
    assert out.index.tolist()==[x.index[1]]
    x.iloc[2:,x.columns.get_loc('LEGROLL')] = np.nan
    pd.testing.assert_frame_equal(rolling.source(x,2021),out)
    assert rolling.source(x,2020).empty


def test_clock_rejects_out_of_order_samples():
    with pytest.raises(ValueError):
        rolling.source(dates().iloc[::-1],2021)


def test_extra_weeks_one_copy_raw_weights_and_signs():
    x = torch.zeros(1107,50,129)
    w = torch.zeros(1107)
    w[:473] = 1.
    y = torch.ones(1107)
    extra = torch.ones(3,50,129)
    xx,yy,ww = rolling.expand((x,y,w),extra,torch.tensor([1.,0.,-1.]))
    assert torch.equal(xx[:1107],x) and torch.equal(xx[1107:],extra)
    assert yy[-3:].tolist()==[1.,0.,0.]
    torch.testing.assert_close(ww/473.,torch.cat([w,torch.ones(3)])/476.,rtol=1.e-6,atol=1.e-11)
    assert w.sum()==473.
