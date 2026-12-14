from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import liquid_legs as liq


def test_capacity_sort_and_cutoff():
    days = pd.bdate_range(end='2025-10-27',periods=26)
    names = [f'ab{i}' for i in range(10)]
    x = pd.DataFrame(np.broadcast_to(np.arange(10,dtype=float),(26,10)).copy(),index=days,columns=names)
    x.iloc[:5] = 1.e9
    x.iloc[-1] = -1.
    x.loc[days[5:],'ab9'] = np.nan
    ref = liq.dollars(x.iloc[5:-1],days[-2],names)
    assert ref==liq.dollars(x,days[-2],names[::-1])
    w,amount = ref
    assert list(w.values())==[.08]*4+[.12]*5+[.08] and amount['ab9']==0.
    assert sum(w.values())==pytest.approx(1.) and sum(max(0,v-.1) for v in w.values())==pytest.approx(.1)
    with pytest.raises(ValueError):
        liq.dollars(x,days[-1],names)
    with pytest.raises(ValueError):
        liq.dollars(x,days[18],names)
    with pytest.raises(ValueError):
        liq.dollars(x,days[-2],names[1:]+names[-1:])


def test_deterministic_ties():
    names = [str(i) for i in range(10)]
    p = pd.DataFrame(50.,index=pd.date_range('2024-02-06',periods=20),columns=names)
    a = liq.dollars(p,p.index[-1],names)
    b = liq.dollars(p,p.index[-1],names[::-1])
    assert a==b
    assert all(a[0][str(i)]==(.12 if i<5 else .08) for i in range(10))
