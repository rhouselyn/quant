"""Compare vote pooling, reciprocal ranks and supervised pooling of seed rankings."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
P6 = ROOT / "outputs/p6_muon_linear_seeds_v1"
SEEDS = range(42, 47)
COLS = [f"rank_{s}" for s in SEEDS]
ARMS = ("BASE", "BAG", "RRF", "MEDIAN", "MODEL", "BAG_HALF")


def dump(path, value):
    save(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def variables(ranks, n):
    ranks = np.sort(ranks, axis=1)
    p = ranks / max(len(ranks)-1, 1)
    return np.column_stack([p.mean(1), p.std(1), p.min(1), p.max(1), (ranks < n).mean(1),
                            (n / (n + 1 + ranks)).mean(1)])


def book(arm, names, ranks, n, sign, coef):
    if not len(names):
        return {}
    x = variables(ranks, n)
    def ordered(score):
        return np.lexsort((names, score))
    base = ordered(ranks.sum(1))
    weights = np.zeros(len(names), dtype=float)
    if arm in ("BAG", "BAG_HALF"):
        weights = (ranks < n).sum(1) / (5*n)
        if arm == "BAG_HALF":
            weights *= .5
            weights[base[:n]] += .5 / n
    else:
        if arm == "RRF":
            chosen = ordered(-x[:, -1])
        elif arm == "MEDIAN":
            chosen = ordered(np.median(ranks, axis=1))
        elif arm == "MODEL":
            top = base[:2*n]
            order = np.lexsort((names[top], -(coef[0]+x[top] @ coef[1:])))
            expert = np.argsort(order)
            chosen = top[np.lexsort((names[top], np.arange(len(top)) + expert))]
        else:
            chosen = base
        weights[chosen[:n]] = 1/n
    return {(sign, names[i]): weights[i] for i in np.flatnonzero(weights)}


def oof_path(seed):
    return P6 / f"P6_MUON_SQRELU/seed{seed}/oof_source.parquet"


def load_training():
    keys = ["date", "symbol"]
    data = None
    for seed in SEEDS:
        fields = ["decision_at", "fold_cutoff", "label_available_at", "amount", "short_ok", "long_r", "short_r"] if data is None else []
        t = pd.read_parquet(oof_path(seed), columns=[*keys, "encoder_score", *fields]).set_index(keys).sort_index()
        assert t.index.is_unique
        if data is None:
            data = t.drop(columns="encoder_score")
        else:
            pd.testing.assert_index_equal(t.index, data.index)
        data[f"s{seed}"] = t.encoder_score
    assert data.decision_at.ge(data.fold_cutoff).all()
    cutoff = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
    mature = data.label_available_at.groupby(level="date").transform("max") < cutoff
    data = data[mature].reset_index()
    assert data.date.nunique() == 408
    return [g for _, g in data.groupby("date")]


def update(group, side, n):
    scores = [f"s{s}" for s in SEEDS]
    g = group.dropna(subset=scores).sort_values("symbol")
    if side == "short":
        liquid = g[g.amount.gt(0) & np.isfinite(g.amount)]
        g = liquid[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok]
    ranks = g[scores].rank(method="first", ascending=side=="short").to_numpy()-1
    x = variables(ranks, n)
    y = (g.long_r if side == "long" else -g.short_r).replace([np.inf, -np.inf], np.nan).rank(pct=True).to_numpy()
    valid = np.isfinite(y) & (ranks.min(1) < 4*n)
    count = int(valid.sum())
    if not count:
        return None
    x = np.column_stack([np.ones(count), x[valid]])
    return count, x.T @ x / count, x.T @ y[valid] / count


def fit(groups, side, n, path):
    done = weeks = total = 0
    xx, xy = np.zeros((7, 7)), np.zeros(7)
    if path.exists():
        old = json.loads(path.read_text())
        done, weeks, total = (old[k] for k in ("done", "weeks", "total"))
        xx, xy = np.array(old["xx"]), np.array(old["xy"])
    for i in range(done, len(groups)):
        v = update(groups[i], side, n)
        if v is not None:
            count, a, b = v
            weeks += 1
            total += count
            xx += a
            xy += b
        if (i+1) % 10 == 0 or i+1 == len(groups):
            dump(path, dict(done=i+1, weeks=weeks, total=total, xx=xx.tolist(), xy=xy.tolist()))
    rate = total / weeks
    coef = np.linalg.solve(rate * xx + np.diag([0.] + [100.]*6), rate * xy)
    return dict(coef=coef.tolist(), weeks=weeks, rows=total)


def preflight():
    upstream = json.loads((P6 / "oof_manifest.json").read_text())
    for seed in SEEDS:
        assert sha(oof_path(seed)) == upstream[str(oof_path(seed))]
    rng = np.random.default_rng(42)
    names = np.array([f"{i:03}" for i in range(50)])
    ranks = np.column_stack([rng.permutation(50) for _ in SEEDS])
    coef = np.ones(7)
    for arm in ARMS:
        w = book(arm, names, ranks, 10, -1, coef)
        w2 = book(arm, names, ranks[:, ::-1], 10, -1, coef)
        assert w.keys() == w2.keys() and np.isclose(sum(w.values()), 1.)
        np.testing.assert_allclose(list(w.values()), list(w2.values()), rtol=0, atol=1.e-12)
    g = pd.DataFrame({f"s{s}": ranks[:, i] for i, s in enumerate(SEEDS)}).assign(symbol=names, long_r=rng.normal(size=50))
    groups = [g]*13
    full = fit(groups, "long", 20, OUT / "smoke_full.json")
    path = OUT / "smoke_resume.json"
    fit(groups[:10], "long", 20, path)
    assert full == fit(groups, "long", 20, path)
    dump(OUT / "ready.json", dict(weights=True, permitted_inputs=True, recovery=True))


def train():
    groups = load_training()
    fits = {side: fit(groups, side, n, OUT / f"moments_{side}.json") for side, n in (("long", 20), ("short", 10))}
    dump(OUT / "fit.json", fits)


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    table = pd.read_parquet(study.ORDERS / phase / study.TAG / "ranks.parquet", filters=[("long_n", "=", 0)])
    groups = dict(tuple(table.groupby(["date", "side"])))
    fits = json.loads((OUT / "fit.json").read_text())
    arms = study.phase_arms(OUT, phase, ARMS)
    orders = {arm: {} for arm in arms}
    for day, logit in signal.items():
        if pd.isna(logit):
            for arm in arms:
                orders[arm][day] = {}
            continue
        side, n, sign = ("long", 20, 1) if logit > 0 else ("short", 10, -1)
        g = groups[day, side]
        names, ranks = g.symbol.to_numpy(), g[COLS].to_numpy(dtype=int)
        assert len(set(names)) == len(names)
        for c in ranks.T:
            np.testing.assert_array_equal(np.sort(c), np.arange(len(names)))
        np.testing.assert_allclose(g.mean_rank, ranks.sum(1)/(5*max(len(names)-1, 1)), atol=1.e-15, rtol=0)
        np.testing.assert_array_equal(names[np.lexsort((names, ranks.sum(1)))][:n], rosters[day, side][:n])
        for arm in arms:
            orders[arm][day] = book(arm, names, ranks, n, sign, np.array(fits[side]["coef"]))
    results = [study.ledger(OUT, phase, arm, frame, schedule, orders[arm]) for arm in arms]
    study.finish(OUT, phase, arms, results)


def publish(attempt):
    prior = ROOT / "outputs/cross_rank_expert_v1/a001/source"
    dep = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py"]
    inputs = [P6 / "oof_manifest.json", *[oof_path(seed) for seed in SEEDS]]
    study.publish("rank_votes", attempt, Path(__file__), ROOT / "docs/research_20261202_rank_votes_protocol.md", dep, inputs,
                  {"preflight": ["ready.json"], "train": ["fit.json", "moments_long.json", "moments_short.json"],
                   "validation": ["selection.json", "validation_metrics.csv"], "history": ["complete.json", "test_metrics.csv"]})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
             "history": lambda: evaluate("test")}[sys.argv[1]]()
