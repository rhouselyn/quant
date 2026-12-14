"""Blend two frozen equity rankers and learn a conditional market risk budget."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import weekly_policy_study as study
from run_cross_rank_expert import save, sha
from run_exposure_vintage import train_net, transform

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs/dataset_v2"
TRAIN = DATA / "snapshots/BQ_F0_r2"
B0 = ROOT / "outputs/linear_seed_ensemble_v1"
ARMS = ("BASE", "HALF", "BASE_GUARD", "HALF_GUARD", "B0_GUARD")


def dump(name, obj):
    save(OUT / name, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def market_features(frame):
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    return frame.assign(**{f"abs_mean_{n}": frame.market_ret1.abs().rolling(n).mean() for n in (1, 4, 13)})


def market(directory):
    frame = pd.read_csv(directory / "market_features.csv", parse_dates=["date"]).set_index("date")
    return market_features(frame)


def model():
    return nn.Sequential(nn.Linear(9, 16), nn.GELU(), nn.Linear(16, 2))


def orders_for(arm, signal, p6, b0, high):
    if pd.isna(signal):
        return {}
    gross = .75 if arm.endswith("_GUARD") and high else 1.
    if signal <= 0:
        return {(-1, symbol): gross / 10 for symbol in p6[:10]}
    share = {"BASE": 0., "HALF": .5, "BASE_GUARD": 0., "HALF_GUARD": .5, "B0_GUARD": 1.}[arm]
    weights = {}
    for names, fraction in ((p6, 1 - share), (b0, share)):
        if fraction:
            for symbol in names[:20]:
                key = (1, symbol)
                weights[key] = weights.get(key, 0.) + fraction * gross / 20
    return weights


def preflight():
    x = market(TRAIN)
    raw = pd.read_csv(TRAIN / "market_features.csv", parse_dates=["date"]).set_index("date")
    pd.testing.assert_frame_equal(x.iloc[:50], market_features(raw.iloc[:50]))
    p6 = [str(n) for n in range(20)]
    b0 = [str(n) for n in range(10, 30)]
    w = orders_for("HALF_GUARD", 1., p6, b0, True)
    assert len(w) == 30 and np.isclose(sum(w.values()), .75)
    assert w[1, "10"] == 2 * w[1, "0"] == 2 * w[1, "20"]
    assert orders_for("HALF", float("nan"), [], [], False) == {}
    torch.manual_seed(7)
    x, y = torch.rand(15, 9), torch.rand(15, 2)
    full = train_net(x, y, OUT / "smoke_full.pt", 14, model)
    partial = OUT / "smoke_resume.pt"
    train_net(x, y, partial, 10, model)
    restored = train_net(x, y, partial, 14, model)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in full.state_dict().items())
    dump("ready.json", {"prefix": True, "resumption": True, "weights": True})


def train():
    labels = pd.read_parquet(TRAIN / "labels.parquet")
    valid = (labels.valid & labels.decision_at.lt(labels.entry_at) & labels.entry_at.lt(labels.exit_at)
             & labels.label_available_at.ge(labels.exit_at) & np.isfinite(labels.ret)
             & labels.label_available_at.lt(pd.Timestamp("2018-01-01", tz="Asia/Shanghai")))
    known = labels.loc[valid, ["date", "symbol", "ret"]]
    assert not known.duplicated(["date", "symbol"]).any()
    returns = known.assign(simple=np.expm1(known.ret)).groupby("date").simple
    y = pd.DataFrame({"absolute_move": returns.mean().abs(), "dispersion": returns.std()})
    y = y.loc[returns.count() >= 30].dropna() * 100
    features = market(TRAIN).loc[y.index]
    lo, med, hi = np.nanpercentile(features, [25, 50, 75], axis=0)
    scale = np.maximum(hi - lo, 1.e-6)
    x = transform(features, med, scale)
    assert np.isfinite(x).all() and len(y) > 800
    net = train_net(torch.tensor(x), torch.tensor(y.to_numpy("float32")), OUT / "net.pt", 120, model)
    with torch.no_grad():
        pred = net(torch.tensor(x)).numpy().astype(float)
    avg, sd = pred.mean(axis=0), pred.std(axis=0)
    assert (sd > 0).all()
    scores = ((pred - avg) / sd).mean(axis=1)
    save(OUT / "training.parquet", lambda p: features.join(y).assign(risk=scores).to_parquet(p))
    dump("fit.json", dict(weeks=len(y), first=str(y.index.min()), last=str(y.index.max()),
                          med=med.tolist(), scale=scale.tolist(), avg=avg.tolist(), sd=sd.tolist(),
                          threshold=float(np.quantile(scores, .8)), features=list(features), net_sha=sha(OUT / "net.pt")))


def evaluate(phase):
    import rank_risk_parent as parent
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    alt = pd.read_parquet(B0 / "orders" / phase / "direct/L20.parquet")
    key = ["date", "symbol"]
    check = ["entry_at", "exit_at", "long_entry", "short_entry", "long_r", "short_r", "short_ok"]
    alt = alt[alt.date.isin(signal.index)]
    pd.testing.assert_frame_equal(frame.set_index(key)[check].sort_index(), alt.set_index(key)[check].sort_index())
    other = {day: [s for _, s in parent.pick_targets(g, 20, 0, 1., 0.)] for day, g in alt.groupby("date")}
    fit = json.loads((OUT / "fit.json").read_text())
    assert sha(OUT / "net.pt") == fit["net_sha"]
    net = model()
    net.load_state_dict(torch.load(OUT / "net.pt", weights_only=True)["state"])
    directory = DATA / "standard_v1/snapshots" / ("validation" if phase == "validation" else "history")
    f = market(directory).loc[signal.index]
    assert list(f) == fit["features"]
    x = transform(f, np.array(fit["med"]), np.array(fit["scale"]))
    with torch.no_grad():
        scores = ((net(torch.tensor(x)).numpy() - fit["avg"]) / fit["sd"]).mean(axis=1)
    high = pd.Series(scores > fit["threshold"], index=signal.index)
    save(OUT / f"{phase}_risk.csv", lambda p: pd.DataFrame({"score": scores, "high": high}).to_csv(p))
    pairs = []
    for arm in arms:
        orders = {}
        for day, logit in signal.items():
            side = "long" if logit > 0 else "short"
            orders[day] = orders_for(arm, logit, rosters.get((day, side), []), other[day], high[day])
        pairs.append(study.ledger(OUT, phase, arm, frame, schedule, orders))
    study.finish(OUT, phase, arms, pairs)


def publish(attempt):
    prior = ROOT / "outputs/cross_rank_expert_v1/a001/source"
    dep = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py", ROOT / "scripts/run_exposure_vintage.py"]
    inputs = [TRAIN / "labels.parquet", TRAIN / "manifest.json", TRAIN / "market_features.csv",
              B0 / "all_validation_locked.json", B0 / "rule_lock.json"]
    for phase, folder in (("validation", "validation"), ("test", "history")):
        inputs += [B0 / "orders" / phase / "direct/L20.parquet",
                   DATA / "standard_v1/snapshots" / folder / "market_features.csv"]
    study.publish("family_risk", attempt, Path(__file__), ROOT / "docs/research_20261202_family_risk_protocol.md",
                  dep, inputs, {"preflight": ["ready.json"], "train": ["net.pt", "fit.json", "training.parquet"],
                                "validation": ["selection.json", "validation_metrics.csv"],
                                "history": ["complete.json", "test_metrics.csv"]})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
