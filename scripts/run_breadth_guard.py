"""Train a daily market-breadth ensemble on market and trading-leg outcomes."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import weekly_policy_study as study
from run_cross_rank_expert import save, sha
from run_exposure_vintage import transform

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
DAILY = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
OOF = ROOT / "outputs/exposure_vintage_v1/a001"
SEEDS = (42, 43, 44)
ARMS = ("BASE", "HALF", "LONG_HALF", "SHORT_HALF", "FLIP")


def dump(name, value):
    save(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def feature_frame(prices):
    ret = prices.pct_change(fill_method=None)
    def fraction(flag, valid):
        return flag.where(valid).mean(axis=1)
    hi = prices.rolling(252, min_periods=126).max()
    lo = prices.rolling(252, min_periods=126).min()
    q = ret.quantile([.1, .9], axis=1).T
    day = pd.DataFrame({"up": fraction(ret > 0, ret.notna()), "surge": fraction(ret > .08, ret.notna()),
                        "drop": fraction(ret < -.08, ret.notna()), "high": fraction(prices >= .95*hi, (prices*hi).notna()),
                        "low": fraction(prices <= 1.05*lo, (prices*lo).notna()), "spread": q[.9]-q[.1]})
    return pd.concat([day.rolling(n).mean().add_suffix(f"_{n}") for n in (1, 5, 20)], axis=1)


def features(days):
    t = pd.read_parquet(DAILY, columns=["date", "symbol", "volume", "close"],
                        filters=[("date", "<=", pd.Timestamp(days.max()))])
    t = t[t.volume.gt(0) & t.close.gt(0)]
    prices = t.pivot(index="date", columns="symbol", values="close").sort_index()
    idx = prices.index.get_indexer(days, method="pad")
    assert (idx >= 0).all() and (prices.index[idx] <= days).all()
    return feature_frame(prices).iloc[idx].set_axis(days)


def model():
    return nn.Sequential(nn.Linear(18, 24), nn.GELU(), nn.Linear(24, 3))


def fit(x, y, path, seed, steps):
    torch.manual_seed(seed)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.02)
    valid = torch.isfinite(y)
    targets = torch.nan_to_num(y)
    assert (valid.sum(0) > 0).all()
    trace = []
    if path.exists():
        state = torch.load(path, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        trace = state["trace"]
    for i in range(len(trace) + 1, steps + 1):
        element = nn.functional.binary_cross_entropy_with_logits(net(x), targets, reduction="none")
        loss = ((element * valid).sum(0) / valid.sum(0)).mean()
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        trace.append(loss.item())
        if i % 10 == 0 or i == steps:
            save(path, lambda p: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
                                                  rng=torch.get_rng_state(), trace=trace), p))
    return net


def predict(x):
    with torch.inference_mode():
        predictions = []
        for seed in SEEDS:
            net = model()
            net.load_state_dict(torch.load(OUT / f"net_{seed}.pt", weights_only=True)["net"])
            predictions.append(net(x).sigmoid().numpy().astype(float))
    return np.mean(predictions, axis=0)


def policy(arm, logit, risk):
    direction = 1 if logit > 0 else -1
    if risk == -direction:
        if arm == "FLIP":
            return -direction, 1.
        if arm == "HALF" or (arm == "LONG_HALF" and direction > 0) or (arm == "SHORT_HALF" and direction < 0):
            return direction, .5
    return direction, 1.


def preflight():
    assert sha(DAILY) == json.loads((TRAIN / "manifest.json").read_text())["sources"][str(DAILY)]
    assert sha(OOF / "oof_training.parquet") == json.loads((OOF / "complete.json").read_text())["hashes"]["oof_training.parquet"]
    prices = pd.DataFrame(np.random.default_rng(42).uniform(5, 8, (290, 12)))
    pd.testing.assert_frame_equal(feature_frame(prices).iloc[:240], feature_frame(prices.iloc[:240]))
    torch.manual_seed(4)
    x, y = torch.rand(24, 18), torch.rand(24, 3)
    y[:8, 2] = float("nan")
    full = fit(x, y, OUT / "smoke_full.pt", 42, 17)
    partial = OUT / "smoke_resume.pt"
    fit(x, y, partial, 42, 10)
    restarted = fit(x, y, partial, 42, 17)
    assert all(torch.equal(v, restarted.state_dict()[k]) for k, v in full.state_dict().items())
    assert policy("SHORT_HALF", -.1, 1) == (-1, .5) and policy("FLIP", .1, -1) == (-1, 1.)
    dump("ready.json", {"causal": True, "recoverable": True, "source_ok": True})


def train():
    t = pd.read_parquet(TRAIN / "labels.parquet")
    good = (t.valid & t.decision_at.lt(t.entry_at) & t.entry_at.lt(t.exit_at) & t.label_available_at.ge(t.exit_at)
            & t.label_available_at.lt(pd.Timestamp("2018-01-01", tz="Asia/Shanghai")) & np.isfinite(t.ret))
    t = t[good].assign(simple=lambda g: np.expm1(g.ret))
    g = t.groupby("date")
    avg = g.simple.mean()
    fractions = t.simple.gt(0).groupby(t.date).mean()
    y = pd.DataFrame({"market_positive": (avg > 0).astype(float), "fraction_positive": fractions})[g.size() >= 30]
    oof = pd.read_parquet(OOF / "oof_training.parquet").set_index("date")
    y["long_wins"] = (oof.long > oof.short).astype(float)
    assert y.long_wins.count() == 408 and len(y) > 800
    f = features(y.index)
    lo, med, hi = np.nanpercentile(f, [25, 50, 75], axis=0)
    scale = np.maximum(hi - lo, 1.e-6)
    x = torch.tensor(transform(f, med, scale))
    for seed in SEEDS:
        fit(x, torch.tensor(y.to_numpy("float32")), OUT / f"net_{seed}.pt", seed, 120)
    score = predict(x).mean(axis=1)
    thresholds = np.quantile(score, [.2, .8]).tolist()
    save(OUT / "training.parquet", lambda p: f.join(y).assign(score=score).to_parquet(p))
    dump("fit.json", dict(weeks=len(y), leg_weeks=int(y.long_wins.count()), first=str(y.index.min()),
                          last=str(y.index.max()), features=list(f), med=med.tolist(), scale=scale.tolist(),
                          cut=thresholds, net_shas=[sha(OUT / f"net_{s}.pt") for s in SEEDS]))


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    params = json.loads((OUT / "fit.json").read_text())
    assert params["net_shas"] == [sha(OUT / f"net_{seed}.pt") for seed in SEEDS]
    f = features(signal.index)
    assert list(f) == params["features"]
    pred = predict(torch.tensor(transform(f, np.array(params["med"]), np.array(params["scale"]))))
    score = pred.mean(axis=1)
    low, high = params["cut"]
    risk = pd.Series(np.where(score > high, 1, np.where(score < low, -1, 0)), index=signal.index)
    save(OUT / f"{phase}_signals.csv", lambda p: pd.DataFrame(pred, index=signal.index, columns=["market", "breadth", "long_leg"])
         .assign(score=score, extreme=risk, original=signal).to_csv(p))
    results = []
    for arm in arms:
        orders = {}
        for day, logit in signal.items():
            if pd.isna(logit):
                orders[day] = {}
                continue
            sign, gross = policy(arm, logit, risk[day])
            side, n = ("long", 20) if sign > 0 else ("short", 10)
            orders[day] = {(sign, s): gross/n for s in rosters[day, side][:n]}
        results.append(study.ledger(OUT, phase, arm, frame, schedule, orders))
    study.finish(OUT, phase, arms, results)


def publish(attempt):
    prior = ROOT / "outputs/cross_rank_expert_v1/a001/source"
    dep = [prior / "rank_risk_parent.py", prior / "run_cross_rank_expert.py", ROOT / "scripts/run_exposure_vintage.py"]
    inputs = [DAILY, TRAIN / "labels.parquet", TRAIN / "manifest.json", OOF / "complete.json", OOF / "oof_training.parquet"]
    study.publish("breadth_guard", attempt, Path(__file__), ROOT / "docs/research_20261202_breadth_guard_protocol.md",
                  dep, inputs, {"preflight": ["ready.json"], "train": ["fit.json", "training.parquet", *[f"net_{s}.pt" for s in SEEDS]],
                                "validation": ["selection.json", "validation_metrics.csv"], "history": ["complete.json", "test_metrics.csv"]})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
