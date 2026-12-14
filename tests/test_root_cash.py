from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_cash as cash


def test_exposure_is_identical_and_cash_is_nonnegative():
    for long in (True,False):
        for n in range(26):
            h = n/100
            for keep in (True,False):
                a,b = cash.exposure(long,h,keep)
                assert min(a,b)>=0 and a+b<=1.+1.e-12
                assert (a-b)==pytest.approx((1 if long else -1)*(1.-2*h))
                assert (1.-a-b)==pytest.approx(0. if keep else 2*h)
    with pytest.raises(ValueError):
        cash.exposure(True,.251,False)


def test_no_pair_without_cost_adjusted_improvement():
    a = np.ones(20)*.02
    assert not cash.guard(a,-a,.1)['keep']
    assert cash.guard(a,-2.*a,.1)['keep']
    assert not cash.guard(a,-2.*a,0.)['keep']
    assert not cash.guard(-a,-2.*a,.1)['keep']
    n = np.r_[-np.ones(15)*.05,np.ones(5)*.02]
    assert not cash.guard(a,n,.2)['keep']
    with pytest.raises(ValueError):
        cash.guard(a,n[:-1],.25)
