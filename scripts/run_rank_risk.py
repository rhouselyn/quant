"""Frozen P6 decision calendar, tail-risk fit, and portfolio replay."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import rank_risk_parent as parent

ROOT = Path(os.environ["QUANT_PROJECT_ROOT"])
OUT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
ARM = "P6_MUON_SQRELU_linear"
ORDERS = ROOT / "outputs/p6_muon_linear_seeds_v1/orders"
LEGACY = ROOT / "outputs/directional_2018"
REFERENCE = ROOT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet"
FEATURES = ["vol5", "vol20", "vol60", "range5", "range20", "range60", "ret1", "ret5", "ret20", "close_pos"]
ARMS = [f"{book}_{risk}" for book in ("top", "buffer") for risk in ("equal", "vol", "net")]
BASE = ARMS[0]
KEY = ["date", "symbol"]
SEEDS = (42, 43, 44)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def atomic(path, save):
    tmp = path.with_suffix(path.suffix + ".tmp")
    save(tmp)
    tmp.replace(path)


def write(name, value):
    atomic(OUT / name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validation_calendar(days):
    paths = [LEGACY / ("features.npz" if s == 42 else f"features_s{s}.npz") for s in SEEDS]
    scores = []
    for path in paths:
        with np.load(path) as cache:
            if not scores:
                dates = pd.DatetimeIndex(cache["dates"])
                indices = dates.get_indexer(days)
                assert dates.is_unique and (indices >= 0).all()
                symbols, available = cache["symbols"], cache["available"][indices]
            np.testing.assert_array_equal(dates, cache["dates"])
            np.testing.assert_array_equal(symbols, cache["symbols"])
            np.testing.assert_array_equal(available, cache["available"][indices])
            scores.append(parent.standard_scores(cache["score"][indices], available))
    groups = parent.groups_for(dict(available=available, score=np.mean(scores, axis=0), symbols=symbols), days)
    groups = [(l[:40], s[:10]) for l, s in groups]
    usable = [i for i, (l, s) in enumerate(groups) if len(l) == 40 and len(s) == 10]
    predictions = []
    roster = ROOT / "outputs/bce_old_roster_vectors_v1"
    labeled = pd.DatetimeIndex(json.loads((roster / "dates.json").read_text())["validation"])
    check_ix = days[usable].get_indexer(labeled)
    assert len(labeled) == 123 and (check_ix >= 0).all()
    trace = pd.read_csv(ROOT / "outputs/bce_resample_low_grid_v1/training_loss.csv")
    for seed, path in zip(SEEDS, paths):
        with np.load(path) as cache:
            z = cache["z"][indices]
        xs = torch.from_numpy(np.stack([parent.stock_inputs(z, i, groups[i])[2] for i in usable]))
        cp = torch.load(ROOT / f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt", weights_only=True, map_location="cpu")
        head = parent.LegPool(False).eval()
        head.load_state_dict(cp["state"])
        with torch.inference_mode():
            logits = head((xs - cp["mu"]) / cp["sd"]).flatten()
            with np.load(roster / f"old_s{seed}_data.npz") as archived:
                np.testing.assert_array_equal(xs[check_ix].numpy(), archived["vx"])
                expected = head((torch.from_numpy(archived["vx"]) - cp["mu"]) / cp["sd"]).flatten()
                torch.testing.assert_close(logits[check_ix], expected, rtol=0, atol=2e-6)
                assert torch.equal(logits[check_ix] > 0, expected > 0)
                loss = nn.functional.binary_cross_entropy_with_logits(expected, torch.tensor(archived["vy"] > 0).float())
                old_loss = trace.loc[(trace.arm == "fixed_5") & (trace.seed == seed)].val_bce.min()
                np.testing.assert_allclose(loss.item(), old_loss, rtol=0, atol=2e-6)
            predictions.append(logits.numpy())
    result = pd.Series(np.nan, index=days, name="logit")
    result.iloc[usable] = np.mean(predictions, axis=0)
    assert np.isfinite(result.iloc[usable]).all()
    return result


def standardized(x, med, scale):
    return np.clip((np.where(np.isfinite(x), x, med) - med) / scale, -8, 8).astype("float32")


def network():
    return nn.Sequential(nn.Linear(len(FEATURES), 32), nn.GELU(), nn.Linear(32, 2), nn.Softplus())


def fit(x, y, checkpoint, epochs, batch):
    torch.manual_seed(42)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    history = []
    if checkpoint.exists():
        cp = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(cp["model"])
        opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        history = cp["history"]
    for epoch in range(len(history), epochs):
        total = 0.
        for ix in torch.randperm(len(x)).split(batch):
            err = y[ix] - model(x[ix])
            loss = torch.maximum(.8 * err, -.2 * err).mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        history.append(total / len(x))
        state = dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), history=history)
        atomic(checkpoint, lambda p: torch.save(state, p))
        print("epoch", epoch + 1, "pinball", history[-1], flush=True)
    return model, history


def train():
    cutoff = pd.Timestamp("2018-01-01", tz="Asia/Shanghai")
    y = pd.read_parquet(DATA / "labels.parquet")
    y = y.loc[y.valid & y.decision_at.lt(y.entry_at) & y.entry_at.lt(y.exit_at)
              & y.label_available_at.ge(y.exit_at) & y.label_available_at.lt(cutoff) & np.isfinite(y.ret)]
    x = pd.read_parquet(DATA / "weekly.parquet", columns=KEY + FEATURES + ["observed"])
    sample = x.loc[x.observed].merge(y, on=KEY, validate="one_to_one").sort_values(KEY)
    raw = sample[FEATURES].to_numpy(float)
    raw[~np.isfinite(raw)] = np.nan
    q1, med, q3 = np.nanpercentile(raw, [25, 50, 75], axis=0)
    scale = np.maximum(q3-q1, 1e-6)
    r = np.expm1(sample.ret.to_numpy(float)) * 100
    target = np.stack([np.maximum(-r, 0), np.maximum(r, 0)], axis=1).astype("float32")
    assert np.isfinite(target).all() and np.isfinite(med).all() and len(sample) > 10000
    _, history = fit(torch.from_numpy(standardized(raw, med, scale)), torch.from_numpy(target),
                     OUT / "training_state.pt", 4, 1024)
    write("fit.json", dict(rows=len(sample), weeks=sample.date.nunique(), first=str(sample.date.min()),
          latest_label=str(sample.label_available_at.max()), med=med.tolist(), scale=scale.tolist(),
          losses=history, model_sha=sha(OUT / "training_state.pt")))


def weights(risk):
    risk = np.asarray(risk, dtype=np.float64)
    valid = np.isfinite(risk) & (risk > 0)
    if not valid.any():
        return np.ones(len(risk)) / len(risk)
    med = np.median(risk[valid])
    inv = 1 / np.clip(np.where(valid, risk, med) / med, .5, 2.)
    return .5 / len(risk) + .5 * inv / inv.sum()


def select(ranked, previous, n, buffered):
    retained = [s for s in ranked[:3*n//2] if s in previous] if buffered else []
    additions = [s for s in ranked[:n] if s not in retained]
    return (retained + additions)[:n]


def preflight():
    x = torch.arange(270, dtype=torch.float32).reshape(27, 10) / 100
    y = x[:, :2]
    continuous, a = fit(x, y, OUT / "smoke_full.pt", 4, 8)
    interrupted = OUT / "smoke_resume.pt"
    fit(x, y, interrupted, 2, 8)
    resumed, b = fit(x, y, interrupted, 4, 8)
    assert a == b and all(torch.equal(v, resumed.state_dict()[k]) for k, v in continuous.state_dict().items())
    assert select(list("abcd"), {"c", "d"}, 2, True) == ["c", "a"]
    assert select(list("abcd"), {"c", "d"}, 2, False) == ["a", "b"]
    assert np.isclose(weights(np.array([1., np.nan, 2.])).sum(), 1)
    np.testing.assert_allclose(weights(np.array([0., np.nan])), [.5, .5])
    dates = pd.read_parquet(ORDERS / "validation" / ARM / "L20.parquet", columns=["date"]).date
    days = pd.DatetimeIndex(sorted(dates.unique()), name="date")
    assert len(days) == 153
    sig = validation_calendar(days)
    atomic(OUT / "validation_calendar.csv", lambda p: sig.to_csv(p))
    write("preflight.json", dict(pass_gate=True, dates=len(sig), usable=int(sig.notna().sum()), reproduced=123,
                                 calendar_sha=sha(OUT / "validation_calendar.csv")))


def load_phase(phase):
    folder = ORDERS / phase / ARM
    frame = pd.read_parquet(folder / "L20.parquet")
    ranks = pd.read_parquet(folder / "ranks.parquet", filters=[("long_n", "=", 0)])
    if phase == "validation":
        assert sha(OUT / "validation_calendar.csv") == json.loads((OUT / "preflight.json").read_text())["calendar_sha"]
        sig = pd.read_csv(OUT / "validation_calendar.csv", parse_dates=["date"]).set_index("date").logit
    else:
        sig = pd.read_csv(ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv",
                          parse_dates=["date"]).set_index("date").fixed_5
        assert len(sig) == 295 and np.isfinite(sig).all()
    frame = frame.loc[frame.date.isin(sig.index)].copy()
    dates = frame[["date", "entry_at", "exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(dates.date, sig.index)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1], dates.entry_at.iloc[1:])
    ranked = {(d, side): g.sort_values(["mean_rank", "symbol"]).symbol.tolist()
              for (d, side), g in ranks.groupby(["date", "side"]) if d in sig.index}
    # Check both separate parent order books before running the stateful picker.
    for side, filename, spec in (("long", "L20", (20, 0, 1., 0.)), ("short", "S10", (0, 10, 0., 1.))):
        book = pd.read_parquet(folder / (filename + ".parquet"))
        for d, g in book.loc[book.date.isin(sig.index)].groupby("date"):
            actual = [s for _, s in parent.pick_targets(g, *spec)]
            assert actual == ranked.get((d, side), [])[:max(spec[:2])], (d, side)
    meta = json.loads((OUT / "fit.json").read_text())
    assert sha(OUT / "training_state.pt") == meta["model_sha"]
    model = network().eval()
    model.load_state_dict(torch.load(OUT / "training_state.pt", weights_only=True)["model"])
    with torch.inference_mode():
        x = standardized(frame[FEATURES].to_numpy(float), np.array(meta["med"]), np.array(meta["scale"]))
        estimates = model(torch.from_numpy(x)).numpy()
    assert np.isfinite(estimates).all()
    frame["risk_long"], frame["risk_short"] = estimates.T
    return frame, sig, ranked, dates


def targets(frame, sig, ranked, arm):
    book, risk = arm.split("_")
    result = {}
    previous, prev_side = set(), ""
    for day, g in frame.groupby("date", sort=True):
        if pd.isna(sig.loc[day]):
            previous, prev_side = set(), ""
            result[day] = {}
            continue
        side = "long" if sig.loc[day] > 0 else "short"
        n, sign = (20, 1) if side == "long" else (10, -1)
        names = select(ranked[day, side], previous if side == prev_side else set(), n, book == "buffer")
        assert len(names) == n and len(set(names)) == n
        rows = g.set_index("symbol").loc[names]
        if risk == "equal":
            allocations = np.full(n, 1/n)
        else:
            allocations = weights(rows["vol20" if risk == "vol" else "risk_" + side].to_numpy())
        assert abs(allocations.sum()-1) <= 1e-12 and (allocations > 0).all()
        result[day] = {(sign, s): float(w) for s, w in zip(names, allocations)}
        # Today's simulated fill first affects the next decision.
        previous = set(rows.index[rows[side + "_entry"]])
        prev_side = side
    return result


def evaluate(phase):
    frame, sig, ranked, dates = load_phase(phase)
    arms = ARMS
    if phase == "test":
        lock = json.loads((OUT / "selection.json").read_text())
        assert lock["sha"] == sha(OUT / "validation_metrics.csv")
        arms = list(dict.fromkeys([BASE, lock["selected"]]))
    weeks, events = [], []
    for arm in arms:
        orders = targets(frame, sig, ranked, arm)
        def picker(g, *_):
            return orders[g.date.iloc[0]]
        for fee, borrow in ((10, .0835), (30, .12)):
            w, e = parent.replay(frame, dates.date, (20, 10, 0., 0.), fee, borrow, target_picker=picker)
            w = w.merge(dates, on="date", validate="one_to_one")
            if phase == "test" and arm == BASE:
                ref = pd.read_parquet(REFERENCE).query("arm == @ARM and mode == 'frozen_bce' and trade_bps == @fee").sort_values("date")
                np.testing.assert_array_equal(w.date, ref.date)
                for col in ("net", "gross_ret", "turnover", "trading_cost", "borrow_cost", "long_w", "short_w"):
                    np.testing.assert_allclose(w[col], ref[col], atol=1e-12, rtol=0)
            weeks.append(w.assign(arm=arm, fee=fee))
            if fee == 10:
                events.append(e.assign(arm=arm))
        print(phase, arm, flush=True)
    weekly = pd.concat(weeks, ignore_index=True)
    atomic(OUT / f"{phase}_weeks.parquet", lambda p: weekly.to_parquet(p, index=False))
    atomic(OUT / f"{phase}_events.parquet", lambda p: pd.concat(events).to_parquet(p, index=False))
    rows = []
    for (arm, fee), g in weekly.groupby(["arm", "fee"]):
        control = weekly.loc[(weekly.arm == BASE) & (weekly.fee == fee)].set_index("date")
        for period, subset in [("all", g), ("through2025", g.loc[g.date.dt.year <= 2025]), *g.groupby(g.date.dt.year)]:
            net = subset.net.to_numpy()
            base = control.loc[subset.date].net.to_numpy()
            diff = net - base
            rows.append(dict(arm=arm, fee=fee, period=str(period), n=len(subset),
                        **parent.independently_calculated(subset), **parent.paired(net, base),
                        gross_bps=subset.gross_ret.mean()*1e4, ex_best3_bps=np.sort(diff)[:-3].mean()*1e4))
    table = pd.DataFrame(rows)
    path = OUT / f"{phase}_metrics.csv"
    atomic(path, lambda p: table.to_csv(p, index=False))
    full = table.loc[table.period.eq("all")].set_index(["arm", "fee"])
    def better(arm, fee):
        cand, base = full.loc[arm, fee], full.loc[BASE, fee]
        return cand.cagr > base.cagr and cand.max_drawdown < base.max_drawdown
    if phase == "validation":
        eligible = [a for a in ARMS[1:] if all(better(a, f) for f in (10, 30)) and
                    (table.loc[(table.arm == a) & (table.fee == 10) & table.period.str.fullmatch(r"20\d\d"),
                         "mean_delta_bps"] > 0).sum() >= 2]
        selected = max(eligible, key=lambda a: min(full.loc[a, f].cagr-full.loc[BASE, f].cagr for f in (10, 30))) if eligible else BASE
        write("selection.json", dict(selected=selected, eligible=eligible, sha=sha(path)))
    else:
        selected = lock["selected"]
        cut = table.loc[table.period.eq("through2025")].set_index(["arm", "fee"])
        passed = selected != BASE and all(better(selected, f) and cut.loc[selected, f].cagr > cut.loc[BASE, f].cagr for f in (10, 30))
        products = ["training_state.pt", "preflight.json", "fit.json", "selection.json", "validation_calendar.csv"]
        products += [p + s for p in ("validation", "test") for s in ("_weeks.parquet", "_events.parquet", "_metrics.csv")]
        write("complete.json", dict(selected=selected, historical_gate=bool(passed), rows=len(weekly),
              files={p:sha(OUT / p) for p in products}))


if __name__ == "__main__":
    {"preflight": preflight, "train": train, "validation": lambda: evaluate("validation"),
     "history": lambda: evaluate("test")}[sys.argv[1]]()
