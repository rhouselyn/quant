"""Size frozen parent orders with a reserve derived from the registered stress fees."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
PARENT = ROOT / "outputs/residual_path_v1/a001"
ARMS = ("BASE", "CASH_BASE", "FUSION", "RESERVED")
FRACTION = 1 / (1 + 2 * .003 + .12 * 7 / 365)
FIELDS = ["net", "gross_ret", "trading_cost", "borrow_cost", "turnover", "long_w", "short_w"]
PROTOCOL = ROOT / "docs/research_20261202_cost_reserve_protocol.md"


def dump(file, data):
    save(OUT / file, lambda p: p.write_text(json.dumps(data, indent=2), encoding="utf8"))


def preflight():
    parent = json.loads((PARENT / "complete.json").read_text())
    assert parent["selected"] == "FUSION"
    for phase in ("validation", "test"):
        for kind in ("events", "weeks"):
            file = f"{phase}_{kind}.parquet"
            assert sha(PARENT / file) == parent["files"][file]
    np.testing.assert_allclose(1 - FRACTION, FRACTION * (2 * .003 + .12 * 7 / 365), atol=1.e-15, rtol=0)
    dump("ready.json", {"parent_orders_verified": True, "budget_identity": True})


def bind():
    dump("fit.json", {"fraction": FRACTION, "parent": sha(PARENT / "complete.json"),
                      "models": json.loads((PARENT / "fit.json").read_text()), "new_gradient_steps": 0})


def attribution(t, arm):
    if arm != "RESERVED":
        return False
    m = t[t.period.eq("all")].set_index(["arm", "fee"])
    return bool((m.loc[arm].cagr > m.loc["CASH_BASE"].cagr).all()
                and (m.loc[arm].max_drawdown < m.loc["FUSION"].max_drawdown).all())


def evaluate(phase, side_fractions=None):
    sig = study.calendar(phase)
    frame, schedule, _ = study.phase_inputs(phase, sig)
    arms = study.phase_arms(OUT, phase, ARMS)
    if "RESERVED" in arms:
        arms = ARMS
    events = pd.read_parquet(PARENT / f"{phase}_events.parquet",
                             columns=["arm", "date", "side", "symbol", "desired"],
                             filters=[("arm", "in", ["BASE", "FUSION"])])
    past = pd.read_parquet(PARENT / f"{phase}_weeks.parquet")
    assert not events.duplicated(["arm", "date", "side", "symbol"]).any()
    fit = json.loads((OUT / "fit.json").read_text())
    if side_fractions is None:
        assert fit["fraction"] == FRACTION
        side_fractions = {s: FRACTION for s in (1, -1)}
    else:
        assert fit["side_fractions"] == {str(s): q for s, q in side_fractions.items()}
    pairs = []
    for arm in arms:
        parent = "BASE" if arm in ("BASE", "CASH_BASE") else "FUSION"
        scaled = arm in ("RESERVED", "CASH_BASE")
        orders = {day: {} for day in sig.index}
        for day, group in events[events.arm.eq(parent)].groupby("date"):
            orders[day] = {(v.side, v.symbol): v.desired * (side_fractions[v.side] if scaled else 1.)
                           for v in group.itertuples()}
        w, e = study.ledger(OUT, phase, arm, frame, schedule, orders)
        if arm == parent:
            keys = ["date", "fee"]
            check = past[past.arm.eq(arm)].set_index(keys).sort_index()
            new = w.set_index(keys).sort_index()
            assert check.index.equals(new.index)
            np.testing.assert_allclose(new[FIELDS], check[FIELDS], atol=1.e-12, rtol=0)
        pairs.append((w, e))
    study.finish(OUT, phase, arms, pairs, attribution, attribution)


def publish(attempt):
    inputs = [PARENT / "complete.json", PARENT / "fit.json"]
    for phase in ("validation", "test"):
        inputs.extend(PARENT / f"{phase}_{kind}.parquet" for kind in ("events", "weeks"))
    deps = [PARENT / "source" / filename for filename in ("rank_risk_parent.py", "run_cross_rank_expert.py")]
    study.publish("cost_reserve", attempt, Path(__file__), PROTOCOL, deps, inputs,
                  {"preflight": ["ready.json"], "train": ["fit.json"],
                   "validation": ["selection.json", "validation_metrics.csv"],
                   "history": ["complete.json", "test_metrics.csv"]}, prerequisite="residual_path_a001_history")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": bind, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
