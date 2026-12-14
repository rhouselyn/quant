"""Bound ex-ante basket shortfall relative to the original equal-weight portfolio."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_cost_basis as basis
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
BASE = ROOT / "outputs/cost_basis_v1/a001"
DATA = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
ARMS = ("BASE", "MATCH", "TAIL", "TAIL_MATCH", "VOL_MATCH", "ALPHA")


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def price_panel(directory, end):
    t = pd.read_parquet(directory / "weekly.parquet", columns=["date", "symbol", "observed", "ret1"],
                        filters=[("date", "<=", pd.Timestamp(end))])
    simple = np.expm1(t.ret1.where(t.observed)).clip(-.4, .4)
    wide = t.assign(r=simple).pivot(index="date", columns="symbol", values="r").sort_index().dropna(how="all")
    return wide.T.fillna(wide.median(axis=1)).T


def scenarios(panel, day, names, sign):
    k = panel.index.searchsorted(day, side="right")
    return sign * panel.iloc[max(0, k-104):k].loc[:, names].to_numpy()


def modify(weights, states, arm):
    if len(states) < 26 or arm == "ALPHA" or not len(weights):
        return weights.copy(), 1.
    gross = weights.sum()
    equal = np.full(len(weights), gross / len(weights))
    ref = states @ equal
    count = max(1, int(np.ceil(.1 * len(states))))
    worst = np.argsort(ref, kind="stable")[:count]
    weight = weights.copy()
    if arm.startswith("TAIL"):
        rank = pd.Series(states[worst].mean(axis=0)).rank().to_numpy()
        strength = (2*rank-1)/len(rank)-1
        weight *= 1+.25*strength
        weight *= gross/weight.sum()
    if arm == "TAIL":
        return weight, 1.
    pnl = states @ weight
    if arm == "VOL_MATCH":
        reference, proposed = np.std(ref, ddof=1), np.std(pnl, ddof=1)
    else:
        reference, proposed = -ref[worst].mean(), -np.partition(pnl, count-1)[:count].mean()
    scale = float(np.clip(reference/proposed, .7, 1.)) if min(reference, proposed) > 0 else 1.
    return weight*scale, scale


def preflight():
    nodes = json.loads((BASE / "complete.json").read_text())
    assert nodes["selected"] == "MODEL" and sha(BASE / "fit.json") == nodes["files"]["fit.json"]
    original = json.loads((BASE / "fit.json").read_text())
    assert sha(BASE / "tree.pkl") == original["tree_sha"]
    rng = np.random.default_rng(15)
    xs = rng.normal(size=(130, 4))
    xs[:, 0] *= 2.5
    w = np.array([.4, .2, .2, .2])
    for arm in ARMS[1:]:
        weights, scale = modify(w, xs[-104:], arm)
        assert .7 <= scale <= 1. and (weights > 0).all() and np.isclose(weights.sum(), scale)
    panel = pd.DataFrame(xs, index=pd.date_range("2010-01-01", periods=len(xs), freq="W-FRI"))
    a = scenarios(panel, panel.index[110], [0, 2], -1)
    panel.iloc[111:] = 10.
    np.testing.assert_array_equal(a, scenarios(panel, panel.index[110], [0, 2], -1))
    dump("ready.json", dict(prefix=True, parent=True, weights=True))


def bind():
    params = json.loads((BASE / "fit.json").read_text())
    dump("fit.json", dict(parent_fit=sha(BASE / "fit.json"), parent_tree=params["tree_sha"], new_gradient_steps=0))


def more_protection(table, name):
    if name == "ALPHA":
        return False
    m = table[table.period.eq("all")].set_index(["arm","fee"]).max_drawdown
    return bool((m.loc[name] < m.loc["ALPHA"]-1.e-12).any())


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    orders = {a: {} for a in arms}
    diagnostics = []
    if len(arms) > 1:
        params = json.loads((OUT / "fit.json").read_text())
        assert sha(BASE / "tree.pkl") == params["parent_tree"]
        f = basis.features(signal.index)
        tree = pickle.loads((BASE / "tree.pkl").read_bytes())
        estimates = pd.Series(tree.predict(f.to_numpy()), index=f.index)
        f["model"] = 2*estimates.groupby(level="date").rank(pct=True)-1
        groups = {d: g.droplevel("date") for d,g in f.groupby(level="date")}
        panel = price_panel(DATA / ("validation" if phase == "validation" else "history"), signal.index.max())
    default = pd.DataFrame(columns=["model"], dtype=float)
    for day, logit in signal.items():
        if pd.isna(logit):
            for a in arms:
                orders[a][day] = {}
            continue
        side, n, sign = ("long", 20, 1) if logit > 0 else ("short", 10, -1)
        names = rosters[day, side][:n]
        orders["BASE"][day] = {(sign,s): 1/n for s in names}
        if len(arms) == 1:
            continue
        raw = basis.allocate(names, n, sign, groups.get(day, default), "MODEL")
        weights = np.array(list(raw.values()))
        states = scenarios(panel, day, names, sign)
        for arm in arms[1:]:
            w, scale = modify(weights, states, arm)
            orders[arm][day] = dict(zip(raw, w))
            diagnostics.append(dict(arm=arm, date=day, scale=scale))
    if diagnostics:
        save(OUT / f"{phase}_risk_scale.csv", lambda p: pd.DataFrame(diagnostics).to_csv(p, index=False))
    results = [study.ledger(OUT, phase, arm, frame, schedule, orders[arm]) for arm in arms]
    if phase == "validation":
        ref = pd.read_parquet(BASE / "validation_weeks.parquet").query("arm=='MODEL'").set_index(["date","fee"])
        actual = results[arms.index("ALPHA")][0].set_index(["date","fee"])
        for field in ("net","gross_ret","trading_cost","turnover","borrow_cost"):
            np.testing.assert_allclose(actual[field],ref.loc[actual.index,field],atol=1.e-12,rtol=0)
    study.finish(OUT, phase, arms, results, extra_validation_gate=more_protection)


def publish(attempt):
    prior = BASE / "source"
    deps = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py", prior / "run_cost_basis.py"]
    inputs = [basis.DAILY, BASE / "tree.pkl", BASE / "fit.json", BASE / "complete.json", BASE / "validation_weeks.parquet",
              DATA / "validation/weekly.parquet", DATA / "history/weekly.parquet"]
    study.publish("tail_budget", attempt, Path(__file__), ROOT / "docs/research_20261202_tail_budget_protocol.md", deps, inputs,
                  {"preflight": ["ready.json"], "train": ["fit.json"], "validation": ["selection.json", "validation_metrics.csv"],
                   "history": ["complete.json", "test_metrics.csv"]}, prerequisite="cost_basis_a001_history")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "train": bind, "validation": lambda: evaluate("validation"),
             "history": lambda: evaluate("test")}[sys.argv[1]]()
