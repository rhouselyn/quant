import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from replay_buffer_2030 import buffer_picker


def frame(order, blocked=()):
    return pd.DataFrame({'symbol':[f'S{i:02}' for i in order],
                         'score_long':np.arange(len(order),0,-1),
                         'score_short':0.,'long_entry':[i not in blocked for i in order]})


def test_retains_previous_within_30_and_never_retains_failed_entry():
    pick=buffer_picker(); spec=(20,0,1.,0.)
    first=pick(frame(range(40),blocked=[0]),*spec)
    assert len(first)==20
    second=pick(frame(list(range(20,30))+list(range(20))+list(range(30,40))),*spec)
    assert (1,'S00') not in second
    assert (1,'S19') in second
    assert len(second)==20 and sum(second.values())==pytest_approx_one()


def pytest_approx_one():
    import pytest
    return pytest.approx(1.)
