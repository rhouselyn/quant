"""Fit forward stock-pair correlation from trailing prices and diversify frozen baskets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import save

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs/dataset_v2"
TRAIN = DATA / "snapshots/BQ_F0_r2"
ARMS = ("BASE", "WEIGHT", "PICK", "MIX")


def dump(path, obj):
    save(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def panel(directory, last):
    cols = ["date", "symbol", "observed", "ret1"]
    t = pd.read_parquet(directory / "weekly.parquet", columns=cols, filters=[("date", "<=", pd.Timestamp(last))])
    raw = np.expm1(t.ret1.where(t.observed)).clip(-.4, .4)
    wide = t.assign(value=raw).pivot(index="date", columns="symbol", values="value").sort_index()
    adjusted = wide.sub(wide.median(axis=1), axis=0)
    return wide, adjusted


def correlation(a):
    observed = np.isfinite(a)
    count = observed.sum(axis=0)
    avg = np.nansum(a, axis=0) / np.maximum(count, 1)
    centered = np.where(observed, a - avg, 0.)
    length = np.linalg.norm(centered, axis=0)
    unit = centered / np.maximum(length, 1.e-12)
    unit[:, count < len(a) / 2] = 0.
    return unit.T @ unit


def features(raw, adj):
    return np.stack([correlation(adj[-13:]), correlation(adj[-52:]), correlation(raw[-52:])], axis=-1)


def moment(raw, adj, i):
    past = np.isfinite(adj[i-51:i+1]).sum(axis=0)
    pool = np.flatnonzero(past >= 26)
    if len(pool) < 2:
        return None
    rng = np.random.default_rng(np.random.SeedSequence([42, int(i)]))
    use = np.sort(rng.choice(pool, min(len(pool), 80), replace=False))
    forward = adj[i+1:i+14, use]
    seen = np.isfinite(forward).astype(float)
    pair = np.triu(seen.T @ seen >= 8, k=1)
    count = int(pair.sum())
    if not count:
        return None
    x = features(raw[i-51:i+1, use], adj[i-51:i+1, use])[pair]
    x = np.column_stack([np.ones(count), x])
    y = correlation(forward)[pair]
    return count, x.T @ x / count, x.T @ y / count


def fit(raw, adj, anchors, checkpoint):
    done, dates, rows = 0, 0, 0
    xx, xy = np.zeros((4, 4)), np.zeros(4)
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        done, dates, rows = (state[k] for k in ("done", "dates", "rows"))
        xx, xy = np.array(state["xx"]), np.array(state["xy"])
    for j in range(done, len(anchors)):
        value = moment(raw, adj, anchors[j])
        if value is not None:
            count, gram, target = value
            dates += 1
            rows += count
            xx += gram
            xy += target
        if (j + 1) % 10 == 0 or j == len(anchors) - 1:
            dump(checkpoint, dict(done=j+1, dates=dates, rows=rows, xx=xx.tolist(), xy=xy.tolist()))
    scale = rows / dates
    return rows, dates, np.linalg.solve(scale * xx + np.diag([0., 100., 100., 100.]), scale * xy)


def allocation(arm, names, n, sign, corr):
    size = min(len(names), n)
    if not size:
        return {}
    base = list(range(size))
    weights = np.zeros(len(names))
    if arm == "WEIGHT":
        core = np.maximum(corr[:size, :size], 0.).copy()
        np.fill_diagonal(core, 0.)
        ranks = pd.Series(core.sum(axis=1)).rank().to_numpy()
        tilted = 1.5 - (ranks - .5) / size
        weights[:size] = tilted / tilted.sum() * size / n
    elif arm == "BASE":
        weights[:size] = 1. / n
    else:
        chosen = []
        penalty = np.zeros(len(names))
        cost = np.arange(len(names), dtype=float) / n
        for _ in range(size):
            i = int(np.argmin(cost + .75 * penalty))
            chosen.append(i)
            cost[i] = np.inf
            penalty = np.maximum(penalty, corr[:, i])
        weights[chosen] = 1. / n
        if arm == "MIX":
            weights *= .5
            weights[base] += .5 / n
    return {(sign, names[i]): w for i, w in enumerate(weights) if w > 0}


def preflight():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(120, 35))
    x[:, 1] = x[:, 0]
    x[:, 2] = -x[:, 0]
    np.testing.assert_allclose(correlation(x)[0, :3], [1, 1, -1])
    days = list(range(51, 100, 4))
    full = fit(x, x, days, OUT / "smoke_full.json")
    partial = OUT / "smoke_resume.json"
    fit(x, x, days[:10], partial)
    restarted = fit(x, x, days, partial)
    np.testing.assert_array_equal(full[2], restarted[2])
    for arm in ARMS:
        weights = allocation(arm, list(range(30)), 20, 1, correlation(x[:, :30]))
        assert np.isclose(sum(weights.values()), 1) and min(weights.values()) > 0
    changed = x.copy()
    changed[54:] *= -1
    np.testing.assert_array_equal(features(x[:54], x[:54]), features(changed[:54], changed[:54]))
    dump(OUT / "ready.json", dict(restarted=True, causal=True, weights=True))


def train():
    wide, residual = panel(TRAIN, "2017-12-31")
    anchors = list(range(51, len(wide) - 13, 4))
    assert wide.index[anchors[-1] + 13] < pd.Timestamp("2018-01-01")
    rows, dates, coef = fit(wide.to_numpy(), residual.to_numpy(), anchors, OUT / "moments.json")
    assert rows > 100000 and np.isfinite(coef).all()
    dump(OUT / "fit.json", dict(rows=rows, anchors=dates, last_observation=str(wide.index[anchors[-1]+13]),
                                 coef=coef.tolist()))


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    orders = {arm: {} for arm in arms}
    coef = np.array(json.loads((OUT / "fit.json").read_text())["coef"])
    directory = DATA / "standard_v1/snapshots" / ("validation" if phase == "validation" else "history")
    raw, residual = panel(directory, signal.index.max())
    for day, logit in signal.items():
        if pd.isna(logit):
            for arm in arms:
                orders[arm][day] = {}
            continue
        n, sign, side = (20, 1, "long") if logit > 0 else (10, -1, "short")
        names = rosters[day, side][:2*n]
        col = raw.columns.get_indexer(names)
        i = raw.index.get_loc(day)
        assert i >= 51 and (col >= 0).all()
        inputs = features(raw.iloc[i-51:i+1, col].to_numpy(), residual.iloc[i-51:i+1, col].to_numpy())
        corr = np.clip(coef[0] + inputs @ coef[1:], -1., 1.)
        for arm in arms:
            orders[arm][day] = allocation(arm, names, n, sign, corr)
    results = [study.ledger(OUT, phase, arm, frame, schedule, orders[arm]) for arm in arms]
    study.finish(OUT, phase, arms, results)


def publish(attempt):
    prior = ROOT / "outputs/cross_rank_expert_v1/a001/source"
    dep = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py"]
    inputs = [d / k for d in (TRAIN, DATA / "standard_v1/snapshots/validation", DATA / "standard_v1/snapshots/history")
              for k in ("weekly.parquet", "manifest.json")]
    study.publish("pair_diversity", attempt, Path(__file__), ROOT / "docs/research_20261202_pair_diversity_protocol.md",
                  dep, inputs, {"preflight": ["ready.json"], "train": ["fit.json", "moments.json"],
                                "validation": ["selection.json", "validation_metrics.csv"],
                                "history": ["complete.json", "test_metrics.csv"]})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
             "history": lambda: evaluate("test")}[sys.argv[1]]()
