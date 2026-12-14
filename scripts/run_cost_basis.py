"""Test turnover-implied investor cost basis and trailing return extremes."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import fit_tree, save, sha

OUT = Path(__file__).resolve().parent.parent
ROOT = study.ROOT
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
DAILY = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
ARMS = ("BASE", "GAIN", "MAX", "MODEL", "PICK", "MIX")


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def gains(price, turnover, rate):
    state = np.full(price.shape[1], np.nan)
    result = np.full(price.shape, np.nan)
    for i, (value, traded) in enumerate(zip(price, turnover)):
        valid = np.isfinite(value) & np.isfinite(traded)
        previous = np.where(np.isfinite(state), state, value)
        state = np.where(valid, previous + rate * traded * (value - previous), state)
        result[i, valid] = 1 - state[valid] / value[valid]
    return result


def features(days):
    cols = ["date", "symbol", "close", "turnover", "volume", "outstanding_share", "amount"]
    t = pd.read_parquet(DAILY, columns=cols, filters=[("date", "<=", pd.Timestamp(days.max()))])
    t = t[t.volume.gt(0) & t.close.gt(0) & t.outstanding_share.gt(0) & t.amount.gt(0)]
    np.testing.assert_allclose(t.volume/t.outstanding_share, t.turnover, rtol=1.e-8, atol=1.e-10)
    assert t.turnover.between(0, 1).all()
    close, turn, amount = (t.pivot(index="date", columns="symbol", values=c).sort_index() for c in ("close", "turnover", "amount"))
    del t
    def weekly(w):
        v = w.where(close.notna()).resample("W-FRI").last().reindex(days)
        return (2*v.rank(axis=1, pct=True)-1).stack().rename_axis(["date", "symbol"])
    out = {}
    for rate, name in ((1., "gain"), (.25, "slow_gain")):
        value = gains(close.to_numpy(), turn.to_numpy(), rate)
        out[name] = weekly(pd.DataFrame(value, index=close.index, columns=close.columns))
    ret = close.pct_change(fill_method=None)
    out["max"] = weekly(ret.rolling(21, min_periods=10).max())
    out["min"] = weekly(ret.rolling(21, min_periods=10).min())
    out["near_high"] = weekly(close / close.rolling(252, min_periods=126).max())
    out["illiquid"] = weekly((ret.abs()/amount).rolling(21, min_periods=10).mean())
    return pd.DataFrame(out).sort_index().fillna(0.).astype("float32")


def allocate(names, n, sign, g, arm):
    chosen = names[:n]
    if not chosen:
        return {}
    if arm == "BASE":
        return {(sign, s): 1/n for s in chosen}
    if arm in ("PICK", "MIX"):
        pool = names[:2*n]
        order = (sign * g.model.reindex(pool).fillna(0.)).rank(ascending=False, method="average").to_numpy()-1
        picked = np.lexsort((np.array(pool), .65*np.arange(len(pool))+.35*order))[:n]
        new = {(sign, pool[i]): 1/n for i in picked}
        if arm == "MIX":
            for s in chosen:
                k = (sign, s)
                new[k] = new.get(k, 0.) + 1/n
            new = {k: .5*v for k, v in new.items()}
        return new
    signal = {"GAIN": "gain", "MAX": "max", "MODEL": "model"}[arm]
    tilt = g[signal].reindex(chosen).fillna(0.).to_numpy(float)
    w = 1 + .5 * sign * (-tilt if arm == "MAX" else tilt)
    w = w / w.sum() * (len(chosen)/n)
    return {(sign, s): v for s, v in zip(chosen, w)}


def preflight():
    assert sha(DAILY) == json.loads((TRAIN / "manifest.json").read_text())["sources"][str(DAILY)]
    p = np.array([[5., 8.], [10., np.nan], [12., 4.]])
    t = np.array([[.5, .5], [.5, np.nan], [.5, .5]])
    a = gains(p, t, 1.)
    np.testing.assert_allclose(a[1, 0], .25)
    np.testing.assert_allclose(a[2, 1], -.5)
    np.testing.assert_equal(a[:2], gains(p[:2], t[:2], 1.))
    days = pd.DatetimeIndex(["2001-01-05", "2001-01-12", "2001-01-19"])
    pd.testing.assert_frame_equal(features(days[:2]), features(days).loc[days[:2]])
    rng = np.random.default_rng(1)
    x = rng.normal(size=(450, 6))
    y, w = rng.uniform(size=len(x)), np.ones(len(x))
    path = OUT / "smoke_resume.pkl"
    full = fit_tree(x, y, w, OUT / "smoke_full.pkl", 6, 3, 6)
    fit_tree(x, y, w, path, 3, 3, 6)
    again = fit_tree(x, y, w, path, 6, 3, 6)
    np.testing.assert_array_equal(full.predict(x), again.predict(x))
    dump("ready.json", dict(prefix=True, gains=True, resume=True))


def train():
    t = pd.read_parquet(TRAIN / "labels.parquet")
    mask = (t.valid & t.decision_at.lt(t.entry_at) & t.entry_at.lt(t.exit_at) & t.label_available_at.ge(t.exit_at)
            & t.label_available_at.lt(pd.Timestamp("2018-01-01", tz="Asia/Shanghai")) & np.isfinite(t.ret))
    labels = t[mask].set_index(["date", "symbol"]).ret.sort_index()
    assert labels.index.is_unique
    days = labels.index.get_level_values("date").unique()
    f = features(days).reindex(labels.index).fillna(0.)
    y = labels.groupby(level="date").rank(pct=True)
    w = 1 / labels.groupby(level="date").transform("size")
    tree = fit_tree(f.to_numpy(), y.to_numpy(), (w/w.mean()).to_numpy(), OUT / "tree.pkl", 150)
    assert tree.n_iter_ == 150
    dump("fit.json", dict(weeks=len(days), rows=len(y), first=str(days.min()), last=str(days.max()),
                          features=list(f), tree_sha=sha(OUT / "tree.pkl")))


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    groups = {}
    if len(arms) > 1:
        params = json.loads((OUT / "fit.json").read_text())
        assert sha(OUT / "tree.pkl") == params["tree_sha"]
        f = features(signal.index)
        assert list(f) == params["features"]
        tree = pickle.loads((OUT / "tree.pkl").read_bytes())
        scores = pd.Series(tree.predict(f.to_numpy()), index=f.index)
        f["model"] = 2*scores.groupby(level="date").rank(pct=True)-1
        groups = {day: g.droplevel("date") for day, g in f.groupby(level="date")}
    empty = pd.DataFrame(columns=["gain", "max", "model"], dtype=float)
    results = []
    for arm in arms:
        orders = {}
        for day, logit in signal.items():
            if pd.isna(logit):
                orders[day] = {}
                continue
            side, n, sign = ("long", 20, 1) if logit > 0 else ("short", 10, -1)
            orders[day] = allocate(rosters[day, side], n, sign, groups.get(day, empty), arm)
        results.append(study.ledger(OUT, phase, arm, frame, schedule, orders))
    study.finish(OUT, phase, arms, results)


def publish(attempt):
    prior = ROOT / "outputs/cross_rank_expert_v1/a001/source"
    deps = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py"]
    study.publish("cost_basis", attempt, Path(__file__), ROOT / "docs/research_20261202_cost_basis_protocol.md", deps,
                  [DAILY, TRAIN / "labels.parquet", TRAIN / "manifest.json"],
                  {"preflight": ["ready.json"], "train": ["fit.json", "tree.pkl"], "validation": ["selection.json", "validation_metrics.csv"],
                   "history": ["complete.json", "test_metrics.csv"]})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
             "history": lambda: evaluate("test")}[sys.argv[1]]()
