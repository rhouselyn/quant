"""Exposure sizing under common, idiosyncratic and reversed shocks."""
from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import exposure_control as control


def test_interior_and_clip():
    assert control.scale(0.,.02,.015,True)==.125
    assert control.scale(.1,.02,.015,True)==pytest.approx(.20)
    assert control.scale(0.,.02,.0001,True)==.25
    assert control.scale(.03,0.,0.,True)==.03
    assert control.scale(.10,.02,.015,False)==.10
    assert control.scale(.25,.1,.02,True)==.25


@pytest.mark.parametrize('h0',[.0,.07,.21,.25])
def test_common_shock(h0):
    a = np.r_[np.full(252,.025),np.full(20,.03)]
    q = control.proposal(a,-a,-.003,'SCALED',h0)
    assert q['trigger']
    assert q['actual']==pytest.approx(q['proxy'])
    assert q['actual']==pytest.approx(max(q['limit'],.015))
    u = control.proposal(a,-a,-.003,'TREND',h0)
    assert u['hedge']+1.e-12>=q['hedge'] and u['hedge']-q['hedge']<.01


def test_no_agreement_needed_from_short_or_fast_for_net():
    x = np.r_[np.full(252,.025),np.full(20,.03)]
    a = control.proposal(x,-x,-.01,'NET')
    b = control.proposal(x,x,-.01,'NET',float('nan'))
    assert a['hedge']==b['hedge'] and a['actual']<b['actual']
    assert control.proposal(x,x,-.01,'CLEAN')['hedge']==0.
    assert control.proposal(x,-x,.01,'NET')['hedge']==0.


def test_invalid():
    with pytest.raises(ValueError):
        control.scale(0.,float('nan'),.02,True)
    with pytest.raises(ValueError):
        control.scale(-.01,.02,.01,True)
    with pytest.raises(ValueError):
        control.proposal(np.ones(272),-np.ones(272),0.,'TREND')
