"""Stage-3 first screening for the weekly-architecture batch (runbook §6.3).

Runs the fixed seed-42 window [2,3,4] comparison of every stage-1/2 arm vs
B0 over the three books (+L40) at 10/30 bps, then assembles the screening
table: economic gate per book, efficiency gate for Q/W arms (median of three
fixed-batch GPU timings), and the A2 mechanism diagnostics.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
from quant_mvp.hierarchy import HierarchicalRanker
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch

R = root / "outputs/weekly_architecture_v1"
PY = sys.executable
ARMS = ["W20", "W80", "Q0", "H32", "P64", "G256", "A2", "F"]
WINDOW = [2, 3, 4]          # pre-registered seed-42 main window
EFFICIENCY_ARMS = {"W20", "W80", "Q0"}


def ensure_compare(arm):
    out = R / "eval" / f"{arm}_s42"
    if (out / "comparisons.json").exists():
        return out
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                    "--candidate", R / "runs" / f"{arm}_s42",
                    "--control", R / "runs" / "B0_s42",
                    "--epochs", *[str(e) for e in WINDOW],
                    "--data", R / "dev_data", "--out", out], check=True)
    return out


def fixed_batch_timing(arm, reps=3, n_batches=3):
    """Median wall time of n_batches fixed forward+backward calls, reps times
    (runbook §3: same machine, same batches, median of >=3 measurements)."""
    cfg = yaml.safe_load((R / "configs" / f"{arm}_s42.yaml").read_text(encoding="utf-8"))
    data = arrays(cfg)
    device = "cuda"
    model = HierarchicalRanker(cfg, data[8]).to(device)
    state = torch.load(R / "runs" / f"{arm}_s42" / "epoch_4.pt",
                       map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.train()
    batches = []
    for b in range(n_batches):
        ts = list(range(300 + b * 16, 316 + b * 16))
        batches.append(make_batch(data, ts, cfg, device))
    timings = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for windows, daily, market, mask in batches:
            _, _, scores, _ = model(windows, daily, market, mask)
            loss = scores.square().mean()
            model.zero_grad(set_to_none=True)
            loss.backward()
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - t0)
    return float(np.median(timings))


rows = []
b0_seconds = pd.read_csv(R / "runs/B0_s42/training_metrics.csv").seconds.median()
for arm in ARMS:
    out = ensure_compare(arm)
    comp = json.loads((out / "comparisons.json").read_text(encoding="utf-8"))
    seconds = pd.read_csv(R / "runs" / f"{arm}_s42/training_metrics.csv").seconds.median()
    row = dict(arm=arm, seconds_per_epoch=seconds, b0_seconds_per_epoch=b0_seconds)
    for book in ("L20", "S10", "LS50"):
        g = comp["comparisons"][f"{book}@10"]
        row[f"{book}_bps"] = g["paired"]["mean_bps"]
        row[f"{book}_nw_t"] = g["paired"]["nw_t"]
        row[f"{book}_gate"] = g["gate"]["passed"]
        row[f"{book}_stress30"] = g["stress30_mean_bps"]
    row["L40_bps"] = comp["comparisons"]["L40@10"]["paired"]["mean_bps"]
    row["rankic_cand"] = comp["comparisons"]["rank_diagnostics"]["mean_rank_ic"]
    row["peak_mib"] = json.loads((R / "runs" / f"{arm}_s42/resources.json")
                                 .read_text(encoding="utf-8"))["peak_cuda_mib"]
    if arm in EFFICIENCY_ARMS:
        med = fixed_batch_timing(arm)
        b0_med = fixed_batch_timing("B0")
        row["fixed_batch_s"] = med
        row["b0_fixed_batch_s"] = b0_med
        row["speedup"] = (b0_med - med) / b0_med
        row["efficiency_ok"] = bool(row["speedup"] >= 0.25 and row["L20_bps"] >= -5.0)
    rows.append(row)
    print(f"{arm}: L20={row['L20_bps']:+.1f} S10={row['S10_bps']:+.1f} LS50={row['LS50_bps']:+.1f} "
          f"t=[{row['L20_nw_t']:+.2f}/{row['S10_nw_t']:+.2f}/{row['LS50_nw_t']:+.2f}] "
          f"gate={row['L20_gate']}/{row['S10_gate']}/{row['LS50_gate']}", flush=True)

frame = pd.DataFrame(rows)
frame.to_csv(R / "screening_s42.csv", index=False)
print(frame[["arm", "L20_bps", "S10_bps", "LS50_bps", "L20_gate", "S10_gate", "LS50_gate"]].to_string(index=False))
print("screening table ->", R / "screening_s42.csv")
