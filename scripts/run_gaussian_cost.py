"""Choose the better of two books under worst-case registered trading fees."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_gaussian_direction as model
import weekly_policy_study as study
from run_cross_rank_expert import sha

PRIOR = study.ROOT / "outputs/gaussian_direction_v1/a001"


def turnover(target, previous):
    return sum(abs(target.get(k, 0.) - previous.get(k, 0.)) for k in sorted(target.keys() | previous.keys()))


def cost_rule(means, names):
    previous = {}
    rows = []
    decision = means.copy()
    for day, mean in means.items():
        if pd.isna(mean):
            previous = {}
            continue
        long = {(1, s): 1/20 for s in names[day, "long"][:20]}
        short = {(-1, s): 1/10 for s in names[day, "short"][:10]}
        tl, ts = turnover(long, previous), turnover(short, previous)
        trading_diff = .003 * (tl-ts)
        borrow = .12 * 7/365 * sum(short.values())
        gross = mean - .08/52
        gap = gross - trading_diff + borrow
        decision.loc[day] = gap
        rows.append(dict(date=day, mean=mean, gross_gap=gross, long_turn=tl, short_turn=ts,
                         trading_diff=trading_diff, borrow=borrow, net_gap=gap))
        previous = long if gap > 0 else short
    return decision, pd.DataFrame(rows)


def preflight():
    complete = model.read(PRIOR / "complete.json")
    lock = model.read(PRIOR / "selection.json")
    assert sha(PRIOR / "selection.json") == complete["selection"]
    assert sha(PRIOR / "fit.json") == lock["fit"]
    dates = pd.date_range("2000-01-07", periods=5, freq="7D")
    means = pd.Series([.1, 0., np.nan, -.1, 0.], index=dates)
    names = {(d,s):list(range(n)) for d in dates for s,n in (("long",20),("short",10))}
    score, details = cost_rule(means, names)
    np.testing.assert_allclose(details.long_turn, [1,0,1,2], atol=1e-12)
    np.testing.assert_allclose(details.short_turn, [1,2,1,0], atol=1e-12)
    assert score.isna().equals(means.isna()) and score.iloc[1] > 0 and score.iloc[-1] < 0
    prefix, _ = cost_rule(means.iloc[:2], names)
    pd.testing.assert_series_equal(prefix, score.iloc[:2])
    model.dump("ready.json", dict(causal_prefix=True, cash_reset=True, fee_identity=True))


def bind():
    fit = model.read(PRIOR / "fit.json")
    model.dump("fit.json", fit)
    assert sha(model.OUT / "fit.json") == sha(PRIOR / "fit.json")


def publish(attempt):
    inputs = [PRIOR / f for f in ("complete.json", "selection.json", "fit.json")]
    inputs += [model.ROSTER / "dates.json", *[model.ROSTER/f"old_s{s}_data.npz" for s in model.SEEDS],
               *[model.PRIOR/f"val_{s}.pt" for s in model.SEEDS]]
    deps = [model.PRIOR / "source/rank_risk_parent.py", study.ROOT/"scripts/run_cross_rank_expert.py",
            Path(model.__file__)]
    study.publish("gaussian_cost", attempt, Path(__file__), study.ROOT /
                  "docs/research_20261203_gaussian_cost_protocol.md", deps, inputs,
                  {"preflight": ["ready.json"], "bind": ["fit.json"],
                   "validation": ["selection.json", "validation_metrics.csv", "validation_weeks.parquet",
                                  "validation_costs.csv", "validation_signals.csv"], "history": ["complete.json"]},
                  prerequisite="gaussian_direction_a001_history")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "bind": bind, "validation": lambda: model.evaluate("validation", cost_rule),
             "history": lambda: model.evaluate("test", cost_rule)}[sys.argv[1]]()
