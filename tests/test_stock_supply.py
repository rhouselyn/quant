from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stock_supply as supply


def test_held_reserve_is_not_reinvested():
    x = pd.DataFrame({'date':['a','a','a','b','b'],'side':[1,1,-1,1,-1],
                      'target':[.5,.25,.25,.25,.75]})
    w = supply.adjust(x,50)
    np.testing.assert_allclose(w.target,[.5*5/6,.25*5/6,.125,.125,.375])
    np.testing.assert_allclose(supply.adjust(x,0).target,[1/3,1/6,0.,0.,0.])
    pd.testing.assert_frame_equal(x,supply.adjust(x,100),check_exact=True)


def test_direction_for_all_admissible_legs():
    long = np.linspace(0.,1.,101)
    short = 1.-long
    for pct in (0,25,50,75,100):
        a,b = supply.capacity(long,short,pct)
        assert np.all((a-b)*(long-short)>=-1.e-12)
        np.testing.assert_allclose((a-b)[50:],(long-short)[50:])
        np.testing.assert_allclose((a-b)[:50],(long-short)[:50]*pct/100)
        assert (a+b<=1.+1.e-12).all()
    with pytest.raises(ValueError):
        supply.capacity(long,short,90)
    with pytest.raises(ValueError):
        supply.capacity([.6],[.45],50)


def test_all_long_or_short_retains_one_side():
    for side in (-1,1):
        x = pd.DataFrame({'date':['a'],'side':[side],'target':[1.]})
        assert supply.adjust(x,25).target.iloc[0]==(.25 if side<0 else 1.)
