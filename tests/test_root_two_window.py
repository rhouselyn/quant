from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import root_two_window as dual
import risk_window_rule
import risk_decision


def test_replication_and_floor():
    rng = np.random.default_rng(741)
    for idx in range(48):
        main = rng.normal(.0005,.012,272)
        other = rng.normal(0.,.01,272)-.7*main
        main[-20:] *= 1. + idx%4
        floor = idx%26 / 100.
        slow = (idx%5-3)*.002
        r = dual.protection(main,other,floor,slow)
        t = risk_decision.compute(main,other,floor,slow,"TREND")
        b = risk_window_rule.assess(main,other,slow,1)
        assert r["XBOTH"]==pytest.approx(b["BOTH"],abs=1.e-12)
        assert r["twenty"]["required"]==t["hedge"]
        assert r["twenty"]["cap"]==pytest.approx(t["ceiling"],abs=1.e-12)
        assert floor<=r["XSYNC"]<=t["hedge"]
        if slow>=0.:
            assert r["XSYNC"]==floor and r["XBOTH"]==0.


def test_clearance_window_and_unchanged_history():
    a = np.r_[np.full(252,.01),np.full(15,.05),np.full(5,-.025)]
    r = dual.protection(a,-a,.03,-1.)
    assert r["twenty"]["net"]==.25 and r["twenty"]["required"]==.25
    assert r["XBOTH"]==0. and r["XSYNC"]==.03
    a[-5:] = .05
    q = dual.protection(a,-a,.03,-1.)
    for k in ("five","twenty"):
        assert r[k]["threshold"]==q[k]["threshold"] and r[k]["cap"]==q[k]["cap"]
    assert q["XBOTH"]==q["XSYNC"]==.25
    assert dual.protection(a,a,.03,-1.)["XSYNC"]==.03


def test_exact_threshold_and_first_feasible_percent():
    a = np.full(272,.01)
    assert dual.protection(a,-a,0.,-1.)["XBOTH"]==0.
    a[-20:] = .012
    q = dual.protection(a,-a,0.,-1.)
    assert q["XBOTH"]==pytest.approx(1/12)
    assert q["XSYNC"]==.09
    assert .012*(1-2*.08)>.01 and .012*(1-2*.09)<.01


def test_invalid_inputs_rejected():
    a = np.zeros(272)
    for args in ((a[1:],a,0.,.3,5),(a,a,.041,0.,20),(a,a,0.,np.nan,20),(a,a,.32,.03,5),
                 (a,a,.02,0.,6),(a,np.full(272,np.inf),.02,.4,5)):
        with pytest.raises(ValueError):
            dual.horizon(*args)
