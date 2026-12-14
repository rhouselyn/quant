"""Fit a single Gaussian direction model on the three frozen basket representations."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

OUT = Path(__file__).resolve().parent.parent
ROSTER = study.ROOT / "outputs/bce_old_roster_vectors_v1"
PRIOR = study.ROOT / "outputs/direction_head_v1/a001"
SEEDS = (42, 43, 44)
ARMS = ("BASE", "MEAN", "CLASS")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def pool(x):
    assert x.shape[1:] == (50, 129) and np.isfinite(x).all()
    return np.column_stack([part.mean(axis=1, dtype=np.float64) for part in (x[:, :40], x[:, 40:])])


def arrays(phase):
    blocks, labels = [], None
    for seed in SEEDS:
        with np.load(ROSTER / f"old_s{seed}_data.npz") as f:
            if phase == "validation":
                values = torch.load(PRIOR / f"val_{seed}.pt", weights_only=True).numpy()
                days = study.calendar(phase).dropna().index
                ix = days.get_indexer(pd.to_datetime(read(ROSTER / "dates.json")[phase]))
                assert len(ix) == 123 and min(ix) >= 0
                np.testing.assert_array_equal(values[ix], f["vx"])
            else:
                values = f["base" if phase == "train" else "hx"]
            blocks.append(pool(values))
            if phase != "test":
                target = f["y" if phase == "train" else "vy"]
                if labels is not None:
                    np.testing.assert_array_equal(labels, target)
                labels = target.astype(float)
    return np.column_stack(blocks), labels


def solve(x, y):
    assert np.isfinite(y).all() and y.min() < 0 < y.max()
    center, scale = x.mean(axis=0), x.std(axis=0)
    keep = scale > 0
    z = (x[:, keep] - center[keep]) / scale[keep]
    pos = y > 0
    means = np.stack([z[~pos].mean(0), z[pos].mean(0)])
    within = LedoitWolf(assume_centered=True, store_precision=False).fit(z - means[pos.astype(int)])
    w = np.linalg.solve(within.covariance_, means[1] - means[0])
    bias = np.log(pos.sum() / (~pos).sum()) - means.mean(0) @ w
    joint = LedoitWolf(assume_centered=True, store_precision=False).fit(
        np.column_stack([z, (y - y.mean()) / y.std()]))
    cov = joint.covariance_
    slope = y.std() * np.linalg.solve(cov[:-1, :-1], cov[:-1, -1])
    return dict(keep=keep.tolist(), center=center[keep].tolist(), scale=scale[keep].tolist(),
                CLASS=[float(bias), w.tolist()], MEAN=[float(y.mean()), slope.tolist()],
                shrinkage=[float(within.shrinkage_), float(joint.shrinkage_)], train_weeks=len(y))


def predict(fit, x, arm):
    z = (x[:, fit["keep"]] - fit["center"]) / fit["scale"]
    bias, slope = fit[arm]
    score = bias + z @ slope
    assert np.isfinite(score).all()
    return score


def preflight():
    ready = read(PRIOR / "ready.json")
    ids = read(PRIOR / "manifest.json")["files"]
    for seed in SEEDS:
        path = ROSTER / f"old_s{seed}_data.npz"
        assert sha(path) == ids[str(path)]
        assert sha(PRIOR / f"val_{seed}.pt") == ready["arrays"][str(seed)]
    dates = read(ROSTER / "dates.json")
    assert len(set(dates["train"])) == 473 and max(dates["train"]) == "2017-12-15"
    assert len(study.calendar("validation")) == 153
    x = np.arange(-6, 7, dtype=float)[:, None]
    y = x.ravel() + .1
    fit = solve(x, y)
    assert fit == solve(x, y)
    a, b = x[y <= 0], x[y > 0]
    variance = (np.square(a-a.mean()).sum() + np.square(b-b.mean()).sum()) / len(x)
    exact = np.log(len(b)/len(a)) + ((x-a.mean())**2-(x-b.mean())**2).ravel()/(2*variance)
    np.testing.assert_allclose(predict(fit, x, "CLASS"), exact)
    assert np.all(np.diff(predict(fit, x, "MEAN")) > 0)
    dump("ready.json", dict(full_refit_identical=True, likelihood_ratio=True, validation_cache=True))


def train():
    x, y = arrays("train")
    assert x.shape == (473, 774)
    dump("fit.json", solve(x, y))


def evaluate(phase, cost_rule=None, targets=None, score_provider=None, controls=(), paired_hypotheses=False, strict=False):
    import rank_risk_parent as parent
    fit = read(OUT / "fit.json")
    if phase == "test":
        lock = read(OUT / "selection.json")
        assert lock["fit"] == sha(OUT / "fit.json") and lock["metrics"] == sha(OUT / "validation_metrics.csv")
        if not lock["selected"]:
            dump("complete.json", dict(validation_pass=False, historical_weeks_scored=0,
                                       selection=sha(OUT / "selection.json")))
            return
        arms = ("BASE", *lock["accepted"]) if paired_hypotheses else ("BASE", lock["selected"])
    else:
        arms = ("BASE", *targets) if targets else (("BASE", "MEAN", "COST") if cost_rule else ARMS)
    signal = study.calendar(phase)
    days = signal.dropna().index
    dates = pd.DatetimeIndex(read(ROSTER / "dates.json")[phase])
    x, y = arrays(phase)
    assert len(x) == len(days)
    if phase == "test":
        np.testing.assert_array_equal(days, dates)
    scores = pd.DataFrame({"BASE": signal})
    for arm in arms[1:]:
        if score_provider:
            values = score_provider(fit, x, arm)
        elif targets:
            values = predict(fit[arm], x, "MEAN")
        else:
            values = predict(fit, x, "MEAN" if arm == "COST" else arm)
        scores[arm] = pd.Series(values, index=days)
    frame, schedule, names = study.phase_inputs(phase, signal)
    if cost_rule:
        scores["COST"], details = cost_rule(scores["COST"], names)
        save(OUT / f"{phase}_costs.csv", lambda p: details.to_csv(p, index=False))
    save(OUT / f"{phase}_signals.csv", lambda p: scores.to_csv(p))
    weeks, metrics = [], []
    for arm in arms:
        orders = {}
        for day, s in scores[arm].items():
            side, sign, n = ("long", 1, 20) if s > 0 else ("short", -1, 10)
            orders[day] = {} if pd.isna(s) else {(sign, name): 1/n for name in names[day, side][:n]}
        weekly, _ = study.ledger(OUT, phase, arm, frame, schedule, orders)
        weeks.append(weekly)
    all_weeks = pd.concat(weeks, ignore_index=True)
    assert not all_weeks.duplicated(["arm", "fee", "date"]).any()
    np.testing.assert_allclose(all_weeks.net, all_weeks.gross_ret-all_weeks.trading_cost-all_weeks.borrow_cost, atol=1e-12, rtol=0)
    save(OUT / f"{phase}_weeks.parquet", lambda p: all_weeks.to_parquet(p, index=False))
    for (arm, fee), w in all_weeks.groupby(["arm", "fee"]):
        ref = all_weeks[(all_weeks.arm == "BASE") & (all_weeks.fee == fee)].set_index("date")
        for period, g in [("all", w), *w.groupby(w.date.dt.year)]:
            base = ref.loc[g.date]
            a, b = parent.independently_calculated(g), parent.independently_calculated(base)
            paired = parent.paired(g.net.to_numpy(), base.net.to_numpy())
            metrics.append(dict(arm=arm, fee=fee, period=str(period), weeks=len(g), **a, **paired,
                                mean_bps=g.net.mean()*1e4, cagr_delta=a["cagr"]-b["cagr"],
                                mdd_delta=a["max_drawdown"]-b["max_drawdown"]))
    table = pd.DataFrame(metrics)
    path = OUT / f"{phase}_metrics.csv"
    save(path, lambda p: table.to_csv(p, index=False))
    t = table.loc[table.period.eq("all")]
    if strict:
        base = t[t.arm=="BASE"].set_index("fee")
        passed = (t.cagr.ge(t.fee.map(base.cagr)) & t.mean_bps.ge(t.fee.map(base.mean_bps))
                  & t.max_drawdown.le(t.fee.map(base.max_drawdown)))
    else:
        passed = t.cagr_delta.ge(-.01) & t.mdd_delta.le(.01) & t.mean_delta_bps.ge(-1)
    accepted = [a for a in arms[1:] if passed[t.arm == a].all()]
    if cost_rule:
        accepted = [a for a in accepted if a == "COST"]
    if targets:
        accepted = [a for a in accepted if a not in ("MEAN", *controls)]
    decision = dict(selected=next(iter(accepted), None), accepted=accepted, metrics=sha(path),
                    fit=sha(OUT / "fit.json"), weeks=sha(OUT / f"{phase}_weeks.parquet"),
                    signals=sha(OUT / f"{phase}_signals.csv"),
                    changed={a:int((scores.loc[days,a].gt(0) != signal.loc[days].gt(0)).sum()) for a in arms})
    if phase == "validation":
        decision["accuracy"] = {a: float(np.mean(scores.loc[dates,a].gt(0).to_numpy() == (y>0))) for a in arms}
        if "CLASS" in arms:
            decision["class_brier"] = float(np.mean((expit(scores.loc[dates,"CLASS"])-(y>0))**2))
        if "MEAN" in arms:
            decision["mean_rmse"] = float(np.sqrt(np.mean((scores.loc[dates,"MEAN"]-y)**2)))
        dump("selection.json", decision)
    else:
        dump("complete.json", dict(**decision, historical_weeks_scored=len(days), historical_pass=bool(accepted),
                                   selection=sha(OUT / "selection.json")))


def publish(attempt):
    inputs = [PRIOR / "ready.json", PRIOR / "manifest.json", ROSTER / "dates.json"]
    for seed in SEEDS:
        inputs.extend([ROSTER / f"old_s{seed}_data.npz", PRIOR / f"val_{seed}.pt"])
    deps = [PRIOR / "source/rank_risk_parent.py", study.ROOT / "scripts/run_cross_rank_expert.py"]
    study.publish("gaussian_direction", attempt, Path(__file__), study.ROOT /
                  "docs/research_20261203_gaussian_direction_protocol.md", deps, inputs,
                  {"preflight": ["ready.json"], "train": ["fit.json"],
                   "validation": ["selection.json", "validation_metrics.csv", "validation_weeks.parquet",
                                  "validation_signals.csv"], "history": ["complete.json"]},
                  prerequisite="direction_head_a001_history")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1] == "publish":
            publish(sys.argv[2])
        else:
            {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
             "history": lambda: evaluate("test")}[sys.argv[1]]()
