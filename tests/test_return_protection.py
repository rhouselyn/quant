"""Costs of returning to a strategic long book, with no market data."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import return_protection as strategy

LEGS = {(1,'a'):1.,(-1,'a'):1.}
PRIOR = {(1,'a'):1.}
YEARS = np.repeat(np.arange(7),10)
W = np.ones(70)/70


def evaluate(long,short,**kw):
    y = np.column_stack([np.broadcast_to(k,(70,)) for k in (long,short)])
    return strategy.value(LEGS,PRIOR,y,W,YEARS,**kw)


@pytest.mark.parametrize('cash',[False,True])
def test_protection_and_roundtrip(cash):
    holdings,d = evaluate(-.04,-.02,cash=cash)
    assert d['protection']==1. and d['value']>0.
    assert d['budget']==(.003 if cash else .006)
    assert holdings==({} if cash else {(-1,'a'):1.})
    target,a = evaluate(.02,-.02,cash=cash)
    assert a['protection']==a['value']==0 and target==PRIOR


def test_expected_entry_is_not_enough():
    assert evaluate(0.,.008,allowance=False)[1]['protection']==1.
    assert evaluate(0.,.008,allowance=True)[1]['protection']==0.


def test_one_exceptional_period():
    v = np.where(YEARS==1,.20,-.003)
    assert evaluate(0.,v,sensitive=False)[1]['protection']>0.
    _,a = evaluate(0.,v)
    assert a['protection']==0. and a['full_gain']>0. and a['full_uncertainty']>a['full_gain']
