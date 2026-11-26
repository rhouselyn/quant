"""Frozen Q1 inputs for the complementary-books experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate_dataset_three_year import phase_proxy, snapshot
from quant_mvp.financial_return import build_model, is_financial, training_anchors
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from quant_mvp.training_state import require_committed_epochs
from r1111_common import sha256

OUT = ROOT / "outputs/complementary_books_v1"
DATASET = ROOT / "outputs/dataset_v2"
TRAIN = DATASET / "snapshots/BQ_F0_r2"
STANDARD = DATASET / "standard_v1/snapshots"
TAPE = DATASET / "replay_inputs_full/raw_open.parquet"
FINAL = {
    "B0": DATASET / "exploratory_F0/runs/research_B0_F0_s42_a1",
    "P6": ROOT / "outputs/group_fox_v1/runs/research_P6_F0_s42_a1",
}
B0_EARLY = ROOT / "outputs/tail_rerank_v1/oof_2010"
B0_MIDDLE = ROOT / "outputs/tail_rerank_v1/oof_2014"
TZ = "Asia/Shanghai"
KEY = ["date", "symbol"]
PHASES = {"selector": (2010, 2014), "bce": (2014, 2018)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def parquet(path, frame):
    temp = path.with_suffix(".partial.parquet")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def cfg_for(run):
    return yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))


def identity(run):
    return {str(run / name): sha256(run / name)
            for name in ("config.yaml", "preprocessing.json", "epoch_8.pt")}


def prepare_prefix(parent, phase, device):
    year, _ = PHASES[phase]
    cutoff = pd.Timestamp(f"{year}-01-01", tz=TZ)
    dates = pd.DatetimeIndex(pd.read_parquet(TRAIN / "sessions.parquet").date)
    cut = dates.searchsorted(cutoff.tz_localize(None))
    cfg = cfg_for(FINAL[parent])
    cfg.update(fit_cutoff=cutoff.isoformat(), train_end=int(cut), valid_end=int(cut + 1),
               epochs=8, seed=42, save_epoch_checkpoints=True, save_epoch_scores=False)
    run = (B0_EARLY if phase == "selector" else B0_MIDDLE) if parent == "B0" else OUT / f"P6_{year}"
    if parent == "P6" and not (run / "epoch_8.pt").exists():
        path = OUT / f"P6_{year}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        cmd = [sys.executable, "-u", str(ROOT / "scripts/run_weekly_architecture.py"), "train",
               "--root", str(OUT), "--dev-data", str(TRAIN), "--cfg", str(path),
               "--run", str(run), "--device", device]
        if (run / "training_state.pt").is_file():
            cmd.append("--resume")
        subprocess.run(cmd, cwd=ROOT, check=True)
    require_committed_epochs(run, range(1, 9))
    assert cfg_for(run) == cfg, f"prefix config mismatch: {run}"
    data = arrays(cfg)
    anchors = training_anchors(cfg, data[2], data[4])
    reserve = max(cfg["temporal_horizon"], cfg["common_training_horizon"])
    assert anchors.max() + reserve < cut
    write(OUT / f"{parent}_{year}_manifest.json", dict(files=identity(run), training_anchors=len(anchors),
          last_auxiliary_anchor=str(dates[anchors.max() + reserve]), cutoff=cutoff.isoformat()))
    return run


def training_frame(phase):
    start, stop = PHASES[phase]
    cutoff = pd.Timestamp(f"{stop}-01-01", tz=TZ)
    schedule = pd.read_parquet(TRAIN / "sessions.parquet").sort_values("date")
    mature = schedule.exit_at.dt.normalize() + pd.Timedelta(hours=18)
    schedule = schedule.loc[schedule.decision_at.ge(pd.Timestamp(f"{start}-01-01", tz=TZ))
                            & schedule.decision_at.lt(schedule.entry_at)
                            & schedule.entry_at.lt(schedule.exit_at) & mature.lt(cutoff)].copy()
    schedule["borrow_days"] = (schedule.exit_at - schedule.entry_at).dt.total_seconds() / 86400
    labels = pd.read_parquet(TRAIN / "labels.parquet")
    frame = labels.loc[labels.date.isin(schedule.date)].copy()
    valid = frame.valid & frame.label_available_at.lt(cutoff) & frame.label_available_at.ge(frame.exit_at)
    frame["long_r"] = frame["short_r"] = np.expm1(frame.ret.where(valid))
    frame["short_ok"] = True
    frame = frame.merge(schedule[["date", "borrow_days"]], on="date", validate="many_to_one")
    assert not frame.duplicated(KEY).any() and frame.date.nunique() == len(schedule)
    return TRAIN, frame, schedule


def evaluation_frame(phase):
    directory = STANDARD / ("validation" if phase == "validation" else "history")
    frame, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                      TAPE.with_name("eligibility.parquet"), phase=phase)
    if phase == "test":
        schedule = schedule.loc[schedule.date.le(pd.Timestamp("2026-10-09"))]
        frame = frame.loc[frame.date.isin(schedule.date)]
    assert len(schedule) == (153 if phase == "validation" else 295)
    np.testing.assert_array_equal(schedule.exit_at.iloc[:-1], schedule.entry_at.iloc[1:])
    return directory, frame, schedule


@torch.inference_mode()
def infer(run, directory, days, device, vectors=False):
    cfg = cfg_for(run)
    assert pd.Timestamp(cfg["fit_cutoff"]).tz_localize(None) <= min(days)
    cfg.update(cache_path=str(directory / "weekly.parquet"),
               market_path=str(directory / "market_features.csv"),
               universe_path=str(directory / "universe.csv"), scores_only=True,
               frozen_preprocessing=read(run / "preprocessing.json"))
    data = arrays(cfg)
    indices = pd.DatetimeIndex(data[6]).get_indexer(days)
    assert (indices >= cfg["lookback"]).all()
    model = build_model(cfg, data[8], data[9]).to(device).eval()
    model.load_state_dict(torch.load(run / "epoch_8.pt", map_location="cpu", weights_only=True))
    scores, zs = [], []
    for offset in range(0, len(indices), 4):
        ts = indices[offset:offset + 4]
        output = model(*make_batch(data, ts, cfg, device))
        score = output.get("decision_score", output["mu_log"]) if is_financial(cfg) else output[2]
        scores.append(score.masked_fill(~torch.as_tensor(data[4][ts], device=device), torch.nan).cpu().numpy())
        if vectors:
            assert not is_financial(cfg)
            zs.append(output[1].cpu().numpy())
    return np.asarray(data[7]), np.concatenate(scores), np.concatenate(zs) if vectors else None


def cached_infer(name, run, directory, days, device, vectors=False):
    cache = OUT / f"{name}.npz"
    meta = cache.with_suffix(".json")
    manifest = dict(model=identity(run), input_sha256=sha256(directory / "manifest.json"),
                    dates=days.strftime("%Y-%m-%d").tolist(), vectors=vectors)
    if cache.exists() and meta.exists():
        assert read(meta) == dict(manifest, output_sha256=sha256(cache)), name
        with np.load(cache) as file:
            return file["symbols"], file["scores"], file["vectors"] if vectors else None
    symbols, scores, z = infer(run, directory, days, device, vectors)
    temp = cache.with_suffix(".partial.npz")
    np.savez(temp, symbols=symbols.astype(str), scores=scores, vectors=z if vectors else np.empty(0))
    temp.replace(cache)
    write(meta, dict(manifest, output_sha256=sha256(cache)))
    return symbols, scores, z


def source_for(directory, frame, days, symbols, scores, features):
    columns = list(dict.fromkeys([*KEY, "amount", *features]))
    raw = pd.read_parquet(directory / "weekly.parquet", columns=columns)
    raw = raw.loc[raw.date.isin(days)]
    source = frame.drop(columns=["amount"], errors="ignore").merge(raw, on=KEY, validate="one_to_one")
    scores = pd.DataFrame(scores, index=days.rename("date"), columns=symbols).stack().rename("score")
    scores.index.names = KEY
    source = source.merge(scores.reset_index(), on=KEY, how="left", validate="one_to_one")
    by_date = source.groupby("date").score
    source["score_long"] = source["score_short"] = (source.score - by_date.transform("mean")) / (
        by_date.transform("std", ddof=0).fillna(0) + 1e-12)
    assert source.loc[source.score_long.notna(), "date"].nunique() == len(days)
    return source
