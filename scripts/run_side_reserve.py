"""Use the original decision to budget borrow fees only on short weeks."""
import json
import sys
from pathlib import Path

import numpy as np

import run_cost_reserve as reserve
import weekly_policy_study as study
from run_cross_rank_expert import sha

FRACTIONS = {1: 1 / (1 + 2 * .003), -1: reserve.FRACTION}
PRIOR = study.ROOT / "outputs/cost_reserve_v1/a001"


def preflight():
    previous = json.loads((PRIOR / "complete.json").read_text())
    assert previous["selected"] == "RESERVED" and not previous["historical_gate"]
    for s, q in FRACTIONS.items():
        np.testing.assert_allclose(1 - q, q * (2 * .003 + (s < 0) * .12 * 7 / 365), atol=1.e-15, rtol=0)
    reserve.preflight()


def bind():
    reserve.dump("fit.json", {"side_fractions": FRACTIONS, "parent": sha(reserve.PARENT / "complete.json"),
                             "prior_uniform_rule": sha(PRIOR / "complete.json"),
                             "models": json.loads((reserve.PARENT / "fit.json").read_text()), "new_gradient_steps": 0})


def publish(attempt):
    p = reserve.PARENT
    inputs = [p / "complete.json", p / "fit.json", PRIOR / "complete.json", PRIOR / "test_metrics.csv"]
    for phase in ("validation", "test"):
        inputs.extend(p / f"{phase}_{kind}.parquet" for kind in ("events", "weeks"))
    deps = [p / "source" / file for file in ("rank_risk_parent.py", "run_cross_rank_expert.py")]
    deps.append(Path(__file__).with_name("run_cost_reserve.py"))
    study.publish("side_reserve", attempt, Path(__file__), study.ROOT / "docs/research_20261202_side_reserve_protocol.md",
                  deps, inputs, {"preflight": ["ready.json"], "train": ["fit.json"],
                                 "validation": ["selection.json", "validation_metrics.csv"],
                                 "history": ["complete.json", "test_metrics.csv"]}, prerequisite="cost_reserve_a001_history")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": bind, "validation": lambda: reserve.evaluate("validation", FRACTIONS),
         "history": lambda: reserve.evaluate("test", FRACTIONS)}[sys.argv[1]]()
