"""Estimate the frequency and size of gains and losses for four observable stock groups."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
DAILY = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
MODELS = ("DISTR", "MEAN", "FRIDAY")
ROUTES = (*MODELS, "DISTR_TILT")
CONTROLS = ("LONG", "SHORT")
PURE = ("LONG_TILT", "SHORT_TILT")


def dump(name, obj):
    save(OUT / name, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def panel(raw, learn):
    def pivot(col):
        return raw.pivot(index="date", columns="symbol", values=col).sort_index()

    vol = pivot("volume")
    opened = pivot("open").where(vol.gt(0))
    close = pivot("close").where(vol.gt(0))
    amount = pivot("amount").where(vol.gt(0)).rolling(20, min_periods=15).mean()
    momentum = close / close.shift(5) - 1
    group = (2 * amount.gt(amount.median(axis=1), axis=0).astype(int)
             + momentum.gt(momentum.median(axis=1), axis=0).astype(int))
    group = group.where(amount.notna() & momentum.notna() & close.gt(0), -1)
    day = close / opened.where(opened > 0) - 1
    night = opened / close.shift().where(close.shift() > 0) - 1
    features, targets = {}, []
    if learn:
        realized = opened.shift(-6) / opened.shift(-1).where(opened.shift(-1) > 0) - 1
    for k in range(4):
        mask = group.eq(k)
        for name, data in (("day", day), ("night", night), ("breadth", day.gt(0).astype(float).where(day.notna()))):
            x = data.where(mask).mean(axis=1)
            features[f"{k}_{name}"] = x
            features[f"{k}_{name}_5"] = x.rolling(5).mean()
        if learn:
            r = realized.where(mask)
            count = r.count(axis=1)
            cols = [r.gt(0).sum(axis=1) / count, 100 * r.clip(lower=0).sum(axis=1) / count,
                    -100 * r.clip(upper=0).sum(axis=1) / count]
            targets.append(np.where(count.to_numpy()[:, None] >= 10, np.column_stack(cols), np.nan))
    return pd.DataFrame(features), group, np.stack(targets, axis=1) if targets else None


def daily(start=None, end=None):
    filters = []
    if start is not None:
        filters.append(("date", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("date", "<=", pd.Timestamp(end)))
    return pd.read_parquet(DAILY, columns=["date", "symbol", "open", "close", "volume", "amount"],
                           filters=filters or None)


def design(f, scaling):
    z = np.clip((f.to_numpy(dtype=float) - scaling["median"]) / scaling["scale"], -4, 4)
    # A small group can be empty at inference. Use its training median for that input.
    z = np.nan_to_num(z)
    return torch.tensor(np.column_stack([z, np.maximum(0, z)]), dtype=torch.float32)


def outputs(net, x, mode):
    v = net(x).reshape(len(x), 4, -1)
    if mode == "MEAN":
        return v.squeeze(-1), None
    logit, u, d = v.unbind(-1)
    p = logit.sigmoid()
    u, d = F.softplus(u) + 1e-5, F.softplus(d) + 1e-5
    return p * u - (1 - p) * d, (logit, u, d)


def train_net(x, y, mode, path, steps):
    torch.manual_seed(42)
    net = nn.Linear(x.shape[1], 4 if mode == "MEAN" else 12)
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.01)
    start = 0
    if path.exists():
        cp = torch.load(path, weights_only=True)
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        start = cp["step"]
    frequency, gain, loss = y.unbind(-1)
    for step in range(start + 1, steps + 1):
        expected, dist = outputs(net, x, mode)
        if dist is None:
            objective = F.huber_loss(expected, gain - loss, delta=2.)
        else:
            logit, u, d = dist
            objective = (F.binary_cross_entropy_with_logits(logit, frequency)
                         + (frequency * u.log() + gain / u + (1 - frequency) * d.log() + loss / d).mean())
        assert torch.isfinite(objective)
        opt.zero_grad()
        objective.backward()
        opt.step()
        if step % 50 == 0 or step == steps:
            save(path, lambda p: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step,
                                                  objective=objective.item()), p))
    return net


def weights(expected, side, capacity, tilt):
    if not len(expected):
        return np.array([])
    if not tilt or np.ptp(expected) == 0:
        return np.full(len(expected), 1. / capacity)
    pos = pd.Series(side * expected).rank().to_numpy()
    factor = .5 + (pos - 1) / (len(expected) - 1)
    return factor * (len(expected) / capacity) / sum(factor)


def preflight():
    raw = daily("2015-01-01", "2015-04-30")
    x, groups, targets = panel(raw, True)
    smoke = design(x.dropna(), dict(median=[0.] * len(x.columns), scale=[1.] * len(x.columns)))
    assert len(smoke) > 10 and torch.isfinite(smoke).all()
    date = x.index[-12]
    xf, gf, yf = panel(raw[raw.date <= date], True)
    pd.testing.assert_frame_equal(xf, x.loc[:date])
    pd.testing.assert_frame_equal(gf, groups.loc[:date, gf.columns])
    assert groups.loc[:date, groups.columns.difference(gf.columns)].eq(-1).all().all()
    np.testing.assert_allclose(yf[:-6], targets[:len(xf)-6], equal_nan=True)
    assert np.isnan(yf[-6:]).all()
    w = weights(np.array([3., 2., 1.]), -1, 10, True)
    assert w[2] > w[1] > w[0] and np.isclose(sum(w), .3)
    x = torch.zeros((4, 2))
    y = torch.ones((4, 4, 3)) * .5
    for mode in MODELS:
        a = train_net(x, y, mode, OUT / f"smoke_{mode}.pt", 11)
        path = OUT / f"resume_{mode}.pt"
        train_net(x, y, mode, path, 3)
        b = train_net(x, y, mode, path, 11)
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    dump("ready.json", dict(prefix=True, six_session_purge=True, restored=list(MODELS)))


def train():
    f, _, targets = panel(daily(end="2017-12-31"), True)
    assert np.isnan(targets[-6:]).all()
    ok = f.notna().all(axis=1) & np.isfinite(targets).all(axis=(1, 2))
    fit = dict(features=list(f), models={})
    for mode in MODELS:
        use = ok & ((f.index.weekday == 4) if mode == "FRIDAY" else True)
        data = f.loc[use]
        lo, med, hi = np.percentile(data, [25, 50, 75], axis=0)
        scaling = dict(median=med.tolist(), scale=np.maximum(hi - lo, 1e-6).tolist())
        x = design(data, scaling)
        y = torch.tensor(targets[use], dtype=torch.float32)
        path = OUT / (mode + ".pt")
        train_net(x, y, mode, path, 200)
        fit["models"][mode] = dict(scaling=scaling, sha256=sha(path), samples=len(data),
                                   first=str(data.index[0].date()), last=str(data.index[-1].date()),
                                   last_exit=str(f.index[f.index.get_loc(data.index[-1]) + 6].date()))
        print(mode, len(data), "dates, 200 updates", flush=True)
    dump("fit.json", fit)


def forecasts(f, fit):
    result, distributions = {}, {}
    for mode, item in fit["models"].items():
        path = OUT / (mode + ".pt")
        assert sha(path) == item["sha256"]
        x = design(f, item["scaling"])
        net = nn.Linear(x.shape[1], 4 if mode == "MEAN" else 12)
        net.load_state_dict(torch.load(path, weights_only=True)["net"])
        with torch.no_grad():
            value, dist = outputs(net, x, mode)
            result[mode] = value.numpy().astype(float) / 100
            if dist:
                distributions[mode] = np.stack([dist[0].sigmoid().numpy(), dist[1].numpy()/100, dist[2].numpy()/100], axis=2)
    return result, distributions


def better(table, arm, reference):
    t = table[table.period.eq("all")].set_index(["arm", "fee"]).sort_index()
    a, b = t.loc[arm], t.loc[reference]
    return bool((a.cagr > b.cagr).all() and (a.sharpe > b.sharpe).all() and (a.max_drawdown < b.max_drawdown).all()
                and (a.mean_delta_bps > b.mean_delta_bps).all())


def evaluate(phase):
    signal = study.calendar(phase)
    if phase == "validation":
        arms = ["BASE", *ROUTES, *CONTROLS, *PURE]
    else:
        arms = study.phase_arms(OUT, phase, ROUTES)
        lock = json.loads((OUT / "pure_lock.json").read_text())
        assert lock["metrics"] == sha(OUT / "validation_metrics.csv")
        for name in lock["eligible"]:
            arms.extend([name.split("_")[0], name])
    frame, schedule, original, expert = prior.baskets(phase, signal)
    f, group, _ = panel(daily(signal.index.min() - pd.Timedelta(days=120), signal.index.max()), False)
    idx = f.index.get_indexer(signal.index, method="pad")
    assert min(idx) >= 0 and (f.index[idx] <= signal.index).all()
    f, group = f.iloc[idx].set_axis(signal.index), group.iloc[idx].set_axis(signal.index)
    fit = json.loads((OUT / "fit.json").read_text())
    assert list(f) == fit["features"]
    pred, dist = forecasts(f, fit)
    states = []
    orders = {a: {} for a in arms}
    days = frame.groupby("date").borrow_days.first()
    for i, day in enumerate(signal.index):
        for arm in arms:
            if arm == "BASE":
                z = signal.loc[day]
                side, cap, sign = ("long", 20, 1) if z > 0 else ("short", 10, -1)
                orders[arm][day] = {} if pd.isna(z) else {(sign,s): 1/cap for s in original.get((day,side), [])[:cap]}
                continue
            mode = arm if arm in MODELS else "DISTR"
            gains = pred[mode][i]
            book, utility = {}, {}
            for side, cap, sign in (("long", 20, 1), ("short", 10, -1)):
                names = expert[day, side]
                k = group.loc[day].reindex(names).fillna(-1).to_numpy(int)
                r = np.where(k >= 0, gains[np.maximum(k, 0)], gains.mean())
                w = weights(r, sign, cap, arm.endswith("TILT"))
                book[side] = {(sign, s): value for s, value in zip(names, w)}
                utility[side] = w @ (sign * r) - (sum(w) * days[day] * .0835 / 365 if sign < 0 else 0)
            side = "long" if utility["long"] >= utility["short"] else "short"
            if arm.startswith(("LONG", "SHORT")):
                side = arm.split("_")[0].lower()
            orders[arm][day] = book[side]
            states.append(dict(arm=arm, date=day, side=side, **utility))
    if phase == "validation" or len(arms) > 1:
        groups = [dict(date=day, model=m, group=k, p=z[i,k,0], gain=z[i,k,1], loss=z[i,k,2])
                  for m,z in dist.items() for i,day in enumerate(signal.index) for k in range(4)]
        save(OUT / f"{phase}_distribution.parquet", lambda path: pd.DataFrame(groups).to_parquet(path, index=False))
    save(OUT / f"{phase}_decisions.csv", lambda path: pd.DataFrame(states).to_csv(path, index=False))
    pairs = [study.ledger(OUT, phase, a, frame, schedule, orders[a]) for a in arms]
    study.finish(OUT, phase, arms, pairs, lambda t,a: a in ROUTES and better(t,a,"BASE"), lambda t,a: better(t,a,"BASE"))
    t = pd.read_csv(OUT / f"{phase}_metrics.csv", dtype={"period": str}, float_precision="round_trip")
    passed = [a for a in PURE if a in arms and better(t, a, a.split("_")[0])]
    dump("pure_lock.json" if phase == "validation" else "pure_history.json",
         dict(eligible=passed, metrics=sha(OUT / f"{phase}_metrics.csv")))


def publish(attempt):
    src = ROOT / "outputs/side_experts_v1/a001/source"
    inputs = [DAILY, prior.M6, *(prior.PAIR / p / "full_L20.parquet" for p in ("validation", "test"))]
    study.publish("breadth_payoffs", attempt, Path(__file__), ROOT / "docs/research_20261203_breadth_payoffs_protocol.md",
                  [src / n for n in ("run_side_experts.py", "rank_risk_parent.py", "run_cross_rank_expert.py")],
                  inputs + [ROOT / "docs/research_20261203_breadth_payoffs_recovery.md",
                            ROOT / "docs/research_20261203_breadth_payoffs_numeric.md"],
                  {"preflight": ["ready.json"], "train": ["fit.json", *(m + ".pt" for m in MODELS)],
                   "validation": ["validation_metrics.csv", "selection.json", "pure_lock.json"],
                   "history": ["complete.json", "pure_history.json"]}, prerequisite="side_experts_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
         "history": lambda: evaluate("test")}[sys.argv[1]]()
