"""Resume stage-3c: only the missing comparisons + summary (idempotent)."""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable

def compare(cand, ctrl, epochs, out):
    if (Path(out) / "comparisons.json").exists():
        print(f"skip {Path(out).name}", flush=True); return
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                    "--candidate", *cand, "--control", *ctrl, "--epochs", *epochs,
                    "--data", str(R / "dev_data"), "--out", str(out)], check=True)

for arm in ("CS", "Q2"):
    for seed, win in ((43, "1,2,3"), (44, "5,6,7")):
        compare([f"{R}/runs/{arm}_s{seed}"], [f"{R}/runs/B0_s{seed}"], [win],
                R / "eval" / f"{arm}_s{seed}")
    compare([f"{R}/runs/{arm}_s42", f"{R}/runs/{arm}_s43", f"{R}/runs/{arm}_s44"],
            [f"{R}/runs/B0_s42", f"{R}/runs/B0_s43", f"{R}/runs/B0_s44"],
            ["2,3,4", "1,2,3", "5,6,7"], R / "eval" / f"{arm}_3seed")

rows = []
for arm in ("CS", "Q2"):
    for tag in ("s42", "s43", "s44", "3seed"):
        p = R / "eval" / f"{arm}_{tag}" / "comparisons.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))
        for book in ("L20", "S10", "LS50"):
            g = c["comparisons"][f"{book}@10"]
            rows.append(dict(arm=arm, seed=tag, book=book,
                             mean_bps=round(g["paired"]["mean_bps"], 1),
                             nw_t=round(g["paired"]["nw_t"], 2),
                             halves=[round(h, 1) for h in g["half_means_bps"]],
                             gate=g["gate"]["passed"]))
pd.DataFrame(rows).to_csv(R / "stage3c_summary.csv", index=False)
for r in rows:
    print(r, flush=True)
print("stage 3c complete", flush=True)
