from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import walk_selection as stepper


@pytest.mark.parametrize('name',stepper.NAMES)
def test_maturity_is_strict_and_incomplete_weeks_are_kept(name):
    start = pd.date_range('2019-01-04',periods=7,freq='W-FRI',tz='Asia/Shanghai')
    c = pd.DataFrame(dict(decision=start,ready=start+pd.Timedelta(weeks=2)))
    raw = np.zeros((7,100))
    raw[:,3:5] = .25
    y = np.array([1.,np.nan,1.,0.,0.,1.,1.])
    after = start[-1]+pd.Timedelta(weeks=4)
    result = stepper.path(name,raw,c,y,after)
    assert [q['known'] for q in result]==[0,0,0,1,1,2,3,6]
    assert [r['step'] for r in result[:6]]==[0,0,0,4,4,4]
    assert result[0]['score']==.005 and result[3]['score']==.25 and result[-1]['score'] is None
    y[2:] = 0.
    raw[5:] = -5.
    assert stepper.path(name,raw,c,y,after)[:5]==result[:5]
    c.loc[0,'ready'] = c.decision[0]
    with pytest.raises(ValueError):
        stepper.path(name,raw,c,y,after)


def test_either_objective_rejects_future_gaps():
    for k in stepper.NAMES:
        with pytest.raises(ValueError):
            stepper.choose(k,np.zeros((2,100)),np.array([1.,np.nan]))
        with pytest.raises(ValueError):
            stepper.choose(k,np.zeros((1,99)),np.array([1.]))
