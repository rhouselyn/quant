"""Stage-3b evaluation driver: per-seed + fused comparisons for W20/W80, and
the Q2/C3/CS single-seed screening (runbook §6.3, §5 fusion order).
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable


def compare(candidate, control, epochs, out):
    if (Path(out) / "comparisons.json").exists():
        print(f"skip {Path(out).name} (exists)", flush=True)
        return
    cmd = [PY, "scripts/eval_weekly_architecture.py", "compare",
           "--candidate", *candidate, "--control", *control,
           "--epochs", *epochs, "--data", str(R / "dev_data"), "--out", out]
    subprocess.run(cmd, check=True)


# W20 / W80: per-seed with fixed windows, then the fused three-seed comparison
for arm in ("W20", "W80"):
    compare([f"{R}/runs/{arm}_s43"], [f"{R}/runs/B0_s43"], ["1,2,3"], f"{R}/eval/{arm}_s43")
    compare([f"{R}/runs/{arm}_s44"], [f"{R}/runs/B0_s44"], ["5,6,7"], f"{R}/eval/{arm}_s44")
    compare([f"{R}/runs/{arm}_s42", f"{R}/runs/{arm}_s43", f"{R}/runs/{arm}_s44"],
            [f"{R}/runs/B0_s42", f"{R}/runs/B0_s43", f"{R}/runs/B0_s44"],
            ["2,3,4", "1,2,3", "5,6,7"], f"{R}/eval/{arm}_3seed")

# Triggered arms: single-seed screening on the fixed seed-42 window
for arm in ("Q2", "C3", "CS"):
    compare([f"{R}/runs/{arm}_s42"], [f"{R}/runs/B0_s42"], ["2", "3", "4"], f"{R}/eval/{arm}_s42")

# ---- summary ------------------------------------------------------------
rows = []
for arm in ("W20", "W80"):
    for tag in ("s42", "s43", "s44", "3seed"):
        p = R / "eval" / f"{arm}_{tag}" / "comparisons.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))
        g = c["comparisons"]["L20@10"]
        rows.append(dict(arm=arm, seed=tag, mean_bps=round(g["paired"]["mean_bps"], 1),
                         nw_t=round(g["paired"]["nw_t"], 2), gate=g["gate"]["passed"]))
for arm in ("Q2", "C3", "CS"):
    p = R / "eval" / f"{arm}_s42" / "comparisons.json"
    if not p.exists():
        continue
    c = json.loads(p.read_text(encoding="utf-8"))
    for book in ("L20", "S10", "LS50"):
        g = c["comparisons"][f"{book}@10"]
        rows.append(dict(arm=arm, seed="s42", book=book, mean_bps=round(g["paired"]["mean_bps"], 1),
                         nw_t=round(g["paired"]["nw_t"], 2), gate=g["gate"]["passed"]))
frame = pd.DataFrame(rows)
frame.to_csv(R / "stage3b_summary.csv", index=False)
print(frame.to_string(index=False), flush=True)
print("stage 3b complete", flush=True)
