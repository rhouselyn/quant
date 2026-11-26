"""Fit and evaluate the CUDA IO contract-quote attention experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from io_native_data import NAMES
from io_quote_attention_model import FEATURE_NAMES, fit, quote_panel
from r1111_common import ROOT, sha256, write_json
from run_io_native import Q, iv_diagnostics
from run_io_weekly import read_index

WEEKLY = ROOT / "outputs/io_weekly_v1"
GRU = ROOT / "outputs/io_native_v1"
OUT = ROOT / "outputs/io_quote_attention_v1"
INPUTS = ["ret5", "ret22", "rv1", "rv5", "rv22", "put_call_volume"]
PROTOCOL = ROOT / "docs/research_20261119_io_quote_attention_protocol.md"
ARMS = ("quote_fixed", "quote_grid_fixed", "quote_grid_open")


def replay_inputs():
    for parent, names in [(WEEKLY, ["weeks.parquet", "chain.parquet", "hedge_calendar.parquet",
                                   "index_sina.parquet", "forecasts.parquet", "oof_residuals.parquet",
                                   "model_weekly.parquet"]),
                          (GRU, ["arrays.npz", "candidates.parquet", "weekly.parquet", "iv_predictions.parquet"])]:
        info = json.loads((parent / "verification.json").read_text(encoding="utf-8"))
        hashes = info.get("artifacts") or info["artifact_sha256"]
        if parent == WEEKLY:
            data = json.loads((parent / "data_manifest.json").read_text(encoding="utf-8"))
            hashes = {**hashes, **{Path(path).name: value for path, value in data["files"].items()}}
        for name in names:
            path = parent / name
            if sha256(path) != hashes[name]:
                raise ValueError(f"frozen parent artifact changed: {path}")
            yield path


def run_training(weeks, old, log):
    if not torch.cuda.is_available():
        raise RuntimeError("this experiment requires CUDA")
    chain = pd.read_parquet(WEEKLY / "chain.parquet")
    quotes, available, windows = quote_panel(chain, read_index(WEEKLY).close, weeks)
    assert (len(chain), len(quotes), int(available.sum(axis=1).max())) == (411914, 1673, 354)
    train = (weeks.phase.eq("train") & weeks.mature).to_numpy()
    ids = np.flatnonzero(train)
    context = np.c_[weeks[INPUTS], old["candidates"][:, :4, -1]]
    train_files = []
    for name, size in [("quote_fixed", 4), ("quote_grid", len(NAMES))]:
        x = [context, old["candidates"][:, :size]]
        y = [weeks.index_r.to_numpy()[:, None], old["target"], old["pnl"][:, :size]]
        (q, iv, pnl), checkpoint = fit(quotes, available, windows, x, y, train, slice(None), name, log)
        torch.save(checkpoint, OUT / f"{name}.pt")
        pred = pd.DataFrame(np.c_[q, pnl], columns=Q + list(NAMES[:size])).assign(date=weeks.date)
        np.save(OUT / f"{name}_iv.npy", iv)
        pred.to_parquet(OUT / f"{name}_forecasts.parquet", index=False)
        errors = []
        for start in range(52, len(ids), 13):
            dest = ids[start:start + 13]
            prefix = train & weeks.exit.lt(weeks.date.iat[dest[0]]).to_numpy()
            (rq, _, rpnl), _ = fit(quotes, available, windows, x, y, prefix, dest, f"{name}_oof_{start}", log)
            value = np.c_[y[0][dest, 0] - rq[:, 1], y[2][dest] - rpnl]
            errors.append(pd.DataFrame(value, columns=["index_r", *NAMES[:size]], index=dest))
        error = pd.concat(errors)
        assert len(error) == 101
        error.assign(date=weeks.date).to_parquet(OUT / f"{name}_oof.parquet")
        train_files += [OUT / f"{name}{s}" for s in (".pt", "_forecasts.parquet", "_iv.npy", "_oof.parquet")]
    return train_files


def score(weeks, arrays):
    from io_quote_attention_replay import evaluate

    runs = {}
    for name in ("quote_fixed", "quote_grid"):
        runs[name] = (pd.read_parquet(OUT / f"{name}_forecasts.parquet"),
                      np.load(OUT / f"{name}_iv.npy"),
                      pd.read_parquet(OUT / f"{name}_oof.parquet"))
    candidates = pd.read_parquet(GRU / "candidates.parquet")
    evaluate(weeks, candidates, runs, OUT, WEEKLY, GRU, ARMS)
    iv_diagnostics(weeks, arrays, runs, candidates, OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "train", "score"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    weeks = pd.read_parquet(WEEKLY / "weeks.parquet")
    assert weeks[weeks.mature].groupby("phase").size().to_dict() == {"train": 153, "validation": 152, "historical": 43}
    arrays = np.load(GRU / "arrays.npz")
    paths = [*replay_inputs(), PROTOCOL, Path(__file__), ROOT / "scripts/io_quote_attention_model.py"]

    def log(row):
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        with (OUT / "cuda_training.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    if args.stage in ("all", "train"):
        (OUT / "cuda_training.jsonl").write_text("", encoding="utf-8")
        training = run_training(weeks, arrays, log)
        write_json(OUT / "lock.json", dict(seed=42, steps=160, features=FEATURE_NAMES,
                   files={p.resolve().relative_to(ROOT).as_posix(): sha256(p)
                          for p in [*paths, *training, OUT / "cuda_training.jsonl"]}))
    if args.stage in ("all", "score"):
        lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
        if any(sha256(ROOT / path) != value for path, value in lock["files"].items()):
            raise ValueError("training lock mismatch")
        score(weeks, arrays)
        log_path = OUT / "cuda_training.jsonl"
        log_events = [json.loads(row) for row in log_path.read_text(encoding="utf-8").splitlines()]
        completed = [row for row in log_events if row["event"] == "complete"]
        if len(completed) != 18:
            raise ValueError("incomplete CUDA fits")
        products = [p for p in OUT.iterdir() if p.is_file() and p.name != "verification.json"]
        write_json(OUT / "verification.json", dict(fits=len(completed), optimizer_steps=len(completed) * 160,
                   peak_gpu_memory_mib=max(r["allocated_mib"] for r in completed),
                   train_seconds=round(sum(r["seconds"] for r in completed), 2),
                   source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [
                       ROOT / "scripts/io_quote_attention_replay.py", ROOT / "scripts/run_io_native.py",
                       ROOT / "scripts/run_io_weekly.py", ROOT / "scripts/io_weekly_fit.py"]},
                   artifacts={p.name: sha256(p) for p in sorted(products)}))
        print("IO quote attention evaluation complete", flush=True)


if __name__ == "__main__":
    main()
