import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import root_plain as rule


def test_stateless_comparison_and_time_cutoff():
    src = ROOT/"docs/evidence/20261214_root_kit/extra_vote.json"
    raw = json.loads(src.read_bytes())
    only = rule.project(raw)
    assert "previous" not in only
    assert not set(only["market"]) & {"forecasts","probability_up","old_long"}
    models = rule.core.load_models()
    a = rule.step(only,models)
    raw["market"].update(forecasts={},probability_up=-9,old_long=True)
    raw["previous"] = -1
    assert a==rule.step(rule.project(raw),models)
    for k,v in a["targets"].items():
        h = sum(x["weight"] for x in v if (x["side"]==1)!=a["decision"]["choose_long"])
        assert h==pytest.approx(a["facts"]["protect"][k])
        assert sum(x["weight"] for x in v)==pytest.approx(1.)
    for bad in (dict(only,previous=None),dict(only,market=dict(only["market"],old_long=True)),
                dict(only,shock=dict(only["shock"],through="2100-05-12"))):
        with pytest.raises(ValueError):
            rule.step(bad,models)


def test_cash():
    item = dict(version="plain/1",market={"date":"2020-01-01","active":False},shock=None,features=None)
    assert rule.step(item,{})["targets"]=={k:[] for k in rule.ARMS}


def test_two_distinct_signals():
    # A persistent decline can be visible without unusually large individual shocks.
    x = np.r_[np.tile([.02,-.025],126),np.full(20,.009)]
    d = rule.scale(x,-x,-.01)["protect"]
    assert d["PULSE"]==0. and d["DEPTH"]>0.
    assert d["UNION"]==d["DEPTH"] and d["SPLIT"]==.5*d["UNION"]
    # A shock that has already been recovered need not leave an outstanding drawdown.
    x[-20:] = np.tile([.06,-.08],10)
    a = rule.scale(x,-x,-.02)["protect"]
    assert a["PULSE"]>0. and a["DEPTH"]==0.
    assert a["UNION"]==a["PULSE"] and a["SPLIT"]==a["UNION"]*.5
    assert all(v==0. for v in rule.scale(x,-x,0.)["protect"].values())
