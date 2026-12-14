"""Learn a weekly cross-sectional ranking from a window of daily OHLC and turnover."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_cost_basis as basis
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
PRIOR = ROOT / "outputs/cost_basis_v1/a001"
ARMS = ("BASE", "CONV", "FUSION", "LONG", "SHORT", "PICK")
SEEDS = (42, 43)


def dump(name, obj):
    save(OUT / name, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def channels(t):
    def wide(col):
        return t.pivot(index="date", columns="symbol", values=col).sort_index()
    close, op, hi, lo, amount, turn = (wide(col) for col in ("close", "open", "high", "low", "amount", "turnover"))
    observed = close.gt(0) & op.gt(0) & hi.gt(0) & lo.gt(0) & amount.gt(0)
    prices = [op / close.shift(), close / op, hi / np.maximum(close, op), lo / np.minimum(close, op)]
    inputs = [(20*np.log(v)).clip(-4, 4) for v in prices]
    inputs += [np.log(amount / amount.rolling(20, min_periods=5).median()).clip(-4, 4), np.log1p(100*turn)]
    inputs = [v.where(observed).replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy("float32") for v in inputs]
    inputs.append(observed.to_numpy("float32"))
    return close.index, close.columns, np.stack(inputs, axis=2)


def windows(days, keys=None):
    t = pd.read_parquet(basis.DAILY, columns=["date", "symbol", "volume", "close", "open", "high", "low", "amount", "turnover"],
                        filters=[("date", "<=", pd.Timestamp(days.max()))])
    calendar, names, a = channels(t[t.volume.gt(0) & t.close.gt(0)])
    if keys is None:
        keys = pd.MultiIndex.from_product([days, names], names=["date","symbol"])
    d = keys.get_level_values("date")
    k = calendar.get_indexer(d, method="pad")
    col = names.get_indexer(keys.get_level_values("symbol"))
    assert (k >= 0).all() and (col >= 0).all()
    # Weekly holiday anchors use only trades observed since the start of that week.
    monday = d - pd.to_timedelta(d.dayofweek, unit="D")
    first = calendar.searchsorted(monday)
    prefix = np.vstack([np.zeros(len(names), dtype=int), np.cumsum(a[:, :, -1], axis=0, dtype=np.int32)])
    valid = prefix[k+1, col] > prefix[first, col]
    k, col, keys = k[valid], col[valid], keys[valid]
    a = np.pad(a, ((19,0), (0,0), (0,0)))
    x = a[k[:, None]+np.arange(20), col[:, None]].transpose(0,2,1)
    return keys, torch.from_numpy(np.ascontiguousarray(x))


class DailyConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(7, 16, 3, padding=1)
        self.second = nn.Conv1d(16, 16, 3, padding=2, dilation=2)
        self.readout = nn.Sequential(nn.Linear(48, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x):
        h = nn.functional.gelu(self.first(x))
        h = nn.functional.gelu(h+self.second(h))
        return self.readout(torch.cat([h[:, :, -1], h.mean(-1), h.amax(-1)], dim=1)).flatten()


def fit(x, y, w, seed, epochs, path, batch=1024):
    torch.manual_seed(seed)
    net = DailyConv()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    trace = []
    if path.exists():
        cp = torch.load(path, weights_only=True)
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        trace = cp["trace"]
        torch.set_rng_state(cp["rng"])
    for epoch in range(len(trace)+1, epochs+1):
        total = 0.
        for sel in torch.randperm(len(x)).split(batch):
            losses = (net(x[sel])-y[sel]).square()*w[sel]
            loss = losses.mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += losses.detach().sum().item()
        trace.append(total/len(x))
        save(path, lambda p: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), trace=trace, rng=torch.get_rng_state()), p))
        print("seed", seed, "epoch", epoch, "weighted loss", trace[-1], flush=True)
    return net


def preflight():
    assert sha(basis.DAILY) == json.loads((TRAIN / "manifest.json").read_text())["sources"][str(basis.DAILY)]
    days = pd.DatetimeIndex(["2001-01-05", "2001-01-12", "2001-01-19"])
    keys, x = windows(days)
    prior_keys, y = windows(days[:2])
    pd.testing.assert_index_equal(prior_keys, keys[:len(prior_keys)])
    torch.testing.assert_close(x[:len(prior_keys)], y, rtol=0, atol=0)
    torch.manual_seed(41)
    t, w = torch.rand(36), torch.ones(36)
    full = fit(x[:36], t, w, 42, 3, OUT / "smoke_full.pt", batch=12)
    path = OUT / "smoke_resume.pt"
    fit(x[:36], t, w, 42, 1, path, batch=12)
    resumed = fit(x[:36], t, w, 42, 3, path, batch=12)
    assert all(torch.equal(p, resumed.state_dict()[k]) for k,p in full.state_dict().items())
    dump("ready.json", dict(prefix=True, restart=True))


def train(seed):
    t = pd.read_parquet(TRAIN / "labels.parquet")
    good = (t.valid & t.decision_at.lt(t.entry_at) & t.entry_at.lt(t.exit_at) & t.label_available_at.ge(t.exit_at)
            & t.label_available_at.lt(pd.Timestamp("2018-01-01", tz="Asia/Shanghai")) & np.isfinite(t.ret))
    labels = t[good].set_index(["date","symbol"]).ret.sort_index()
    assert labels.index.is_unique
    keys, x = windows(labels.index.get_level_values("date").unique(), labels.index)
    labels = labels.loc[keys]
    y = 2*labels.groupby(level="date").rank(pct=True)-1
    w = 1/labels.groupby(level="date").transform("size")
    fit(x, torch.tensor(y.to_numpy("float32")), torch.tensor((w/w.mean()).to_numpy("float32")), seed, 4, OUT / f"net_{seed}.pt")
    dump(f"fit_{seed}.json", dict(rows=len(x), weeks=keys.get_level_values("date").nunique(),
                                   checkpoint=sha(OUT / f"net_{seed}.pt")))
    if seed == SEEDS[-1]:
        info = [json.loads((OUT / f"fit_{s}.json").read_text()) for s in SEEDS]
        assert len({f["rows"] for f in info}) == 1
        dump("fit.json", dict(seeds=list(SEEDS), members=info, epochs=4, tree=sha(PRIOR / "tree.pkl")))


def infer(x, members):
    predictions = []
    with torch.inference_mode():
        for seed, info in zip(SEEDS, members):
            path = OUT / f"net_{seed}.pt"
            assert sha(path) == info["checkpoint"]
            net = DailyConv().eval()
            net.load_state_dict(torch.load(path, weights_only=True)["net"])
            predictions.append(torch.cat([net(b) for b in x.split(2048)]).numpy())
    return np.mean(predictions, axis=0)


def evaluate(phase):
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase, signal)
    arms = study.phase_arms(OUT, phase, ARMS)
    conv, cost = {}, {}
    if len(arms) > 1:
        params = json.loads((OUT / "fit.json").read_text())
        keys, x = windows(signal.index)
        pred = pd.Series(infer(x, params["members"]), index=keys, name="model")
        del x
        ranks = 2*pred.groupby(level="date").rank(pct=True)-1
        conv = {d:g.droplevel("date").to_frame() for d,g in ranks.groupby(level="date")}
        if "FUSION" in arms:
            assert sha(PRIOR / "tree.pkl") == params["tree"]
            f = basis.features(signal.index)
            tree = pickle.loads((PRIOR / "tree.pkl").read_bytes())
            pred = pd.Series(tree.predict(f.to_numpy()), index=f.index, name="model")
            r = 2*pred.groupby(level="date").rank(pct=True)-1
            cost = {d:g.droplevel("date").to_frame() for d,g in r.groupby(level="date")}
    empty = pd.DataFrame(columns=["model"], dtype=float)
    results = []
    for arm in arms:
        orders = {}
        for day, logit in signal.items():
            if pd.isna(logit):
                orders[day] = {}
                continue
            side, n, sign = ("long", 20, 1) if logit > 0 else ("short", 10, -1)
            names = rosters[day, side]
            method = "PICK" if arm == "PICK" else "MODEL"
            if arm == "BASE" or (arm in ("LONG", "SHORT") and arm.lower() != side):
                method = "BASE"
            weights = basis.allocate(names, n, sign, conv.get(day,empty), method)
            if arm == "FUSION":
                other = basis.allocate(names, n, sign, cost.get(day,empty), "MODEL")
                weights = {k:.5*(v+other[k]) for k,v in weights.items()}
            orders[day] = weights
        results.append(study.ledger(OUT, phase, arm, frame, schedule, orders))
    study.finish(OUT, phase, arms, results)


def publish(attempt):
    src = PRIOR / "source"
    deps = [src / "rank_risk_parent.py", src / "run_cross_rank_expert.py", src / "run_cost_basis.py"]
    inputs = [basis.DAILY, TRAIN / "labels.parquet", TRAIN / "manifest.json", PRIOR / "tree.pkl", PRIOR / "fit.json"]
    study.publish("daily_conv", attempt, Path(__file__), ROOT / "docs/research_20261202_daily_conv_protocol.md", deps, inputs,
                  {"preflight": ["ready.json"], "seed42": ["net_42.pt", "fit_42.json"],
                   "seed43": ["net_43.pt", "fit_43.json", "fit.json"], "validation": ["selection.json", "validation_metrics.csv"],
                   "history": ["complete.json", "test_metrics.csv"]}, prerequisite="cost_basis_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight": preflight, "seed42": lambda: train(42), "seed43": lambda: train(43),
         "validation": lambda: evaluate("validation"), "history": lambda: evaluate("test")}[sys.argv[1]]()
