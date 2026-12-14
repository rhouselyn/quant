from pathlib import Path
import sys

import pandas as pd
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_six as six
import run_lite_guard as trial


def build():
    dates = pd.bdate_range(end='2025-05-30',periods=283)
    names = [str(i) for i in range(110)]
    row = {'date':'2025-05-29','b0':dict.fromkeys(names[:20],.05),'p6':names[20:30],'active':True,'trend':.01}
    prices = pd.DataFrame(np.ones((len(dates),110)),columns=names,index=dates)
    prices.iloc[-2,:20] = 1.04
    prices.iloc[-2,20:30] = 1.11
    return prices,row


def test_losses_use_only_the_p6_slice_and_ignore_future():
    px,m = build()
    h = trial.losses(px,m)
    assert h['short'][-1]==pytest.approx(.11)
    assert h['long'][-1]==pytest.approx(-.04)
    px.iloc[-1] = 22.
    px.iloc[-2,30:] = 17.
    assert h==trial.losses(px,m)
    with pytest.raises(ValueError):
        trial.losses(px.iloc[1:],m)


def test_no_alternative_roster_or_other_signal():
    px,m = build()
    item = dict(version='six/1',market=dict(m,t2=m['p6']),features=None,shock=trial.losses(px,m))
    with pytest.raises(ValueError):
        six.step(item,{})
    cash = dict(version='six/1',market=dict(date=m['date'],active=False),features=None,shock=None)
    assert six.step(cash,{})['targets']=={'PLAIN6':[]}
    with pytest.raises(ValueError):
        six.step(dict(cash,old_long=True),{})
