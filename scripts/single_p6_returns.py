"""Fit projected simple returns from one P6 checkpoint; run from its frozen attempt."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from replay_source import phase_proxy, independently_calculated, pick_targets, replay

ROOT = Path(os.environ["QUANT_PROJECT_ROOT"])
OUT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/dataset_v2"
RUN = ROOT / "outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1"
ARMS = {"absolute": ["absolute"], "market": ["common", "relative"],
        "industry": ["common", "between", "within"]}
FEES = [(10, .0835), (30, .12)]
KEY = ["date", "symbol"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, operation):
    tmp = path.with_name("partial_" + path.name)
    operation(tmp)
    tmp.replace(path)


def note(path, value):
    save(path, lambda tmp: tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                                       allow_nan=False), encoding="utf8"))


def directory(phase):
    return DATA / ("snapshots/BQ_F0_r2" if phase == "train" else "standard_v1/snapshots/" + phase)


def history_gate():
    lock = read(OUT / "validation_lock.json")
    assert lock["metrics_sha"] == sha(OUT / "validation_metrics.csv")
    return lock["passed"]


def phase_days(phase):
    start, end = {"train": ("1900", "2018-01-01"), "validation": ("2018", "2021-01-01"),
                  "history": ("2021-01-08", "2026-10-10")}[phase]
    return pd.Timestamp(start), pd.Timestamp(end)


def checked_part(path):
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return False
    assert read(receipt)["sha256"] == sha(path), path
    return True


@torch.inference_mode()
def export(phase, probe=False):
    dest = OUT / ("gpu_probe" if probe else phase)
    dest.mkdir(exist_ok=True)
    if phase == "history" and not history_gate():
        note(dest / "index.json", {"skipped": "validation gate"})
        return
    raw = directory(phase)
    cfg = yaml.safe_load((RUN / "config.yaml").read_text(encoding="utf8"))
    cfg.update(cache_path=str(raw / "weekly.parquet"), market_path=str(raw / "market_features.csv"),
               universe_path=str(raw / "universe.csv"), scores_only=True,
               frozen_preprocessing=read(RUN / "preprocessing.json"))
    data = arrays(cfg)
    dates = pd.DatetimeIndex(data[6])
    begin, end = phase_days(phase)
    indices = np.flatnonzero((dates >= begin) & (dates < end) & data[4].any(axis=1))
    assert len(indices) and indices.min() >= cfg["lookback"] - 1
    if probe:
        indices = indices[:3]
    ids, symbols = data[8], np.asarray(data[7], dtype=str)
    model = build_model(cfg, ids, data[9]).cuda().eval()
    model.load_state_dict(torch.load(RUN / "epoch_8.pt", weights_only=True, map_location="cpu"))
    captured = []
    hook = model.final_norm.register_forward_hook(lambda _, args, z: captured.append(z.detach()))
    pieces = []
    try:
        for offset in range(0, len(indices), 24):
            path = dest / f"part_{offset:04d}.npz"
            pieces.append(path.name)
            if checked_part(path):
                continue
            ts = indices[offset:offset + 24]
            features = []
            for pos in range(0, len(ts), 3):
                selected = ts[pos:pos + 3]
                captured.clear()
                prediction = model(*make_batch(data, selected, cfg, torch.device("cuda")))
                assert len(captured) == 1
                z = torch.nn.functional.normalize(captured[0], dim=-1).reshape(len(selected), len(ids), -1)
                mean = torch.expm1(prediction["mu_log"] + .5 * prediction["scale_log"].square())
                features.append(torch.cat([z, mean.unsqueeze(-1)], dim=-1).cpu().numpy())
            x = np.concatenate(features)
            mask = data[4][ts]
            assert np.isfinite(x[mask]).all()
            save(path, lambda tmp: np.savez(tmp, dates=dates[ts].values, symbols=symbols, ids=ids,
                                           mask=mask, x=x, market=data[3][ts]))
            note(path.with_suffix(".json"), {"sha256": sha(path)})
            print(phase, offset + len(ts), "/", len(indices), flush=True)
    finally:
        hook.remove()
    note(dest / "index.json", {"parts": pieces, "weeks": len(indices), "start": str(dates[indices[0]]),
                               "end": str(dates[indices[-1]]), "checkpoint": sha(RUN / "epoch_8.pt")})


def rows(phase):
    dest = OUT / phase
    for part in read(dest / "index.json")["parts"]:
        path = dest / part
        assert checked_part(path)
        with np.load(path, allow_pickle=False) as data:
            x, market, masks = data["x"], data["market"], data["mask"]
            symbols, ids = data["symbols"], data["ids"]
            for i, day in enumerate(data["dates"]):
                mask = masks[i]
                matrix = np.column_stack((x[i, mask], np.broadcast_to(market[i], (mask.sum(), len(market[i])))))
                yield pd.Timestamp(day), symbols[mask], ids[mask], matrix.astype(float)


def projections(x, groups):
    common = x.mean(axis=0, keepdims=True)
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    group = np.zeros((len(counts), x.shape[1]))
    np.add.at(group, idx, x)
    group = (group / counts[:, None])[idx]
    return dict(absolute=x, common=common, relative=x-common, between=group-common, within=x-group)


class Moments:
    """Week-weighted sufficient statistics for a single projected regression."""
    def __init__(self, n):
        self.gram = np.zeros((n + 2, n + 2))
        self.weeks = 0

    def add(self, xy):
        v = np.column_stack((np.ones(len(xy)), xy))
        self.gram += v.T @ v / len(v)
        self.weeks += 1

    def solve(self, strength, intercept):
        gram = self.gram / self.weeks
        x, y = gram[:-1, :-1], gram[:-1, -1]
        start = int(not intercept)
        penalty = np.maximum(np.diag(x)[1:] - x[0, 1:]**2, 1e-12)
        matrix = x + np.diag(np.r_[0., strength * penalty])
        coef = np.zeros(len(y))
        coef[start:] = np.linalg.solve(matrix[start:, start:], y[start:])
        return coef

    def error(self, coef):
        v = np.r_[coef, -1.]
        return float(v @ self.gram @ v / self.weeks)


def fit():
    labels = pd.read_parquet(directory("train") / "labels.parquet",
                             columns=[*KEY, "ret", "valid", "exit_at", "label_available_at"])
    mature = labels.label_available_at
    keep = labels.valid & np.isfinite(labels.ret) & (labels.exit_at <= mature) & (mature < pd.Timestamp("2018", tz="Asia/Shanghai"))
    labels = labels.loc[keep].set_index(KEY, verify_integrity=True).sort_index()
    labels["y"] = np.expm1(labels.ret)
    periods = {"early": {}, "late": {}, "full": {}}
    samples = 0
    for day, symbols, ids, x in rows("train"):
        if day not in labels.index.levels[0]:
            continue
        y = labels.loc[day].reindex(symbols)
        finite = np.isfinite(y.y.to_numpy())
        sets = [("full", finite)]
        if day < pd.Timestamp("2014"):
            sets.append(("early", finite & (y.label_available_at < pd.Timestamp("2014", tz="Asia/Shanghai")).to_numpy()))
        else:
            sets.append(("late", finite))
        samples += int(finite.sum())
        for name, mask in sets:
            if not mask.any():
                continue
            xy = np.column_stack((x[mask], y.y.to_numpy()[mask]))
            for component, v in projections(xy, ids[mask]).items():
                stats = periods[name]
                if component not in stats:
                    stats[component] = Moments(x.shape[1])
                stats[component].add(v)
    models = {}
    for component, full in periods["full"].items():
        intercept = component in ("absolute", "common")
        scores = [(periods["late"][component].error(periods["early"][component].solve(s, intercept)), -s)
                  for s in (.001, .01, .1, 1.)]
        loss, neg = min(scores)
        models[component] = dict(coef=full.solve(-neg, intercept).tolist(), penalty=-neg, inner_mse=loss)
    note(OUT / "fit.json", dict(models=models, samples=samples, weeks={p: v["common"].weeks for p,v in periods.items()},
                                train_sha=sha(OUT / "train/index.json")))


def predictions(x, groups, models):
    parts = projections(x, groups)
    values = {}
    for name, part in parts.items():
        coef = np.asarray(models[name]["coef"])
        values[name] = coef[0] + part @ coef[1:]
    return {arm: sum(values[c] for c in components) for arm, components in ARMS.items()}


def orders(group, score):
    # Pass only decision-time columns. Neither realized fills nor future returns enter a decision.
    g = group[["symbol", "amount", "short_ok", "borrow_days", score]].rename(columns={score: "score_long"}).copy()
    g["score_short"] = g.score_long
    estimates = g.set_index("symbol").score_long
    books = [{}, pick_targets(g, 20, 0, 1., 0.), pick_targets(g, 0, 10, 0., 1.)]
    fee, borrow = FEES[0]
    rewards = [sum(w * (side * estimates[s] - fee/10000 - (side < 0)*borrow*g.borrow_days.iloc[0]/365)
                   for (side, s), w in book.items()) for book in books]
    return books[int(np.argmax(rewards))]


def evaluate(phase):
    arms = list(ARMS) if phase == "validation" else history_gate()
    if not arms:
        note(OUT / "complete.json", {"history": "withheld", "passed": []})
        return
    models = read(OUT / "fit.json")["models"]
    frames = []
    for day, symbols, ids, x in rows(phase):
        frames.append(pd.DataFrame(dict(date=day, symbol=symbols, **predictions(x, ids, models))))
    signal = pd.concat(frames, ignore_index=True)
    assert np.isfinite(signal[arms].to_numpy()).all() and not signal.duplicated(KEY).any()
    save(OUT / (phase + "_scores.parquet"), lambda tmp: signal[[*KEY, *arms]].to_parquet(tmp, index=False))
    raw = directory(phase)
    tape = DATA / "replay_inputs_full"
    frame, schedule, _ = phase_proxy(raw, read(raw/"manifest.json"), tape/"raw_open.parquet", tape/"eligibility.parquet", phase=phase)
    start, end = phase_days(phase)
    schedule = schedule.loc[(schedule.date >= start) & (schedule.date < end)]
    assert len(schedule) == (153 if phase == "validation" else 295)
    frame = frame.loc[frame.date.isin(schedule.date)].merge(signal, on=KEY, how="left", validate="one_to_one")
    assert set(frame.loc[frame[arms[0]].notna(), "date"]) == set(schedule.date)
    refs = read(OUT / "reference.json")[phase]
    metrics, ledgers, locked, audits = [], [], [], []
    for arm in arms:
        decisions = {day: orders(g, arm) for day,g in frame.groupby("date")}
        passed = True
        for fee, borrow in FEES:
            w, events = replay(frame, schedule.date, (20, 10, 0., 0.), fee, borrow,
                               target_picker=lambda g, *_: decisions[g.date.iloc[0]])
            w = w.merge(schedule[["date","entry_at","exit_at"]], on="date", validate="one_to_one")
            gross = (events.side * events.filled * events.asset_r.fillna(0.)).groupby(events.date).sum().reindex(w.date,fill_value=0).to_numpy() if len(events) else np.zeros(len(w))
            np.testing.assert_allclose(w.net, gross - w.turnover*fee/10000 - w.short_w*borrow*(w.exit_at-w.entry_at).dt.total_seconds()/86400/365, atol=1e-12,rtol=0)
            vals = independently_calculated(w)
            m = [float(vals["cagr"]), float(w.net.mean()*10000), float(vals["max_drawdown"])]
            ref = refs[str(fee)]
            ok = [m[0] >= ref[0], m[1] >= ref[1], m[2] <= ref[2]]
            metrics.append(dict(arm=arm, fee=fee, cagr=m[0], mean_bps=m[1], max_drawdown=m[2],
                                cagr_pass=ok[0], bps_pass=ok[1], drawdown_pass=ok[2],
                                weeks=len(w), cash_weeks=sum(not b for b in decisions.values())))
            passed &= all(ok)
            ledgers.append(w.assign(arm=arm,fee=fee))
            if fee == 10 and len(events):
                audits.append(events.assign(arm=arm))
        if passed:
            locked.append(arm)
    file = OUT / (phase+"_metrics.csv")
    save(file, lambda tmp: pd.DataFrame(metrics).to_csv(tmp,index=False))
    save(OUT/(phase+"_weeks.parquet"), lambda tmp: pd.concat(ledgers).to_parquet(tmp,index=False))
    save(OUT/(phase+"_orders.parquet"), lambda tmp: (pd.concat(audits) if audits else pd.DataFrame()).to_parquet(tmp,index=False))
    note(OUT / ("validation_lock.json" if phase=="validation" else "complete.json"),
         dict(passed=locked, metrics_sha=sha(file), fit_sha=sha(OUT/"fit.json"), scores_sha=sha(OUT/(phase+"_scores.parquet"))))
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


def preflight():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 7))
    ids = np.arange(40) % 3
    p = projections(x, ids)
    np.testing.assert_allclose(p["common"]+p["between"]+p["within"], x, atol=1e-14)
    np.testing.assert_allclose(p["common"]+p["relative"], x, atol=1e-14)
    stats = Moments(x.shape[1]-1)
    stats.add(x)
    for intercept in (True, False):
        assert np.isfinite(stats.solve(.01, intercept)).all()
    models = {k: {"coef": rng.normal(size=8)} for k in p}
    assert all(len(v)==40 for v in predictions(x, ids, models).values())
    path = OUT / "resume_smoke.npz"
    save(path, lambda tmp: np.savez(tmp, x=x))
    if path.with_suffix(".json").exists():
        assert checked_part(path)
    else:
        assert not checked_part(path)
    note(path.with_suffix(".json"), {"sha256": sha(path)})
    assert checked_part(path)
    with np.load(path) as resumed:
        np.testing.assert_array_equal(resumed["x"], x)
    note(OUT / "preflight.json", {"passed": True, "arms": list(ARMS)})


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "preflight":
        preflight()
    elif action == "gpu_probe":
        export("train", probe=True)
    elif action == "export":
        export(sys.argv[2])
    elif action == "fit":
        fit()
    elif action == "evaluate":
        evaluate(sys.argv[2])
    else:
        raise ValueError(action)
