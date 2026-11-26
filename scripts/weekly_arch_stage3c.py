"""Stage-3c: seeds for the CS arm (single-seed S10/LS50 gate) and the Q2
efficiency candidate, then their three-seed fused comparisons."""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable

def train_arm(arm, seed):
    cfg = R / "configs" / f"{arm}_s{seed}.yaml"
    run_dir = R / "runs" / f"{arm}_s{seed}"
    log = R / "logs" / f"{arm}_s{seed}.log"
    print(f"=== train {arm}_s{seed}", flush=True)
    p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train", "--cfg", cfg,
                        "--run", run_dir], stdout=open(log, "w", encoding="utf-8"),
                       stderr=subprocess.STDOUT)
    if p.returncode:
        raise SystemExit(f"{arm}_s{seed} failed; read {log}")
    subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores", "--cfg", cfg,
                    "--run", run_dir], stdout=open(log.with_suffix('.scores.log'), 'w', encoding='utf-8'),
                   stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                    "--data", R/"dev_data", "--out", R/"eval"/f"{arm}_s{seed}_epochs"], check=True)

for arm in ("CS", "Q2"):
    for seed in (43, 44):
        train_arm(arm, seed)

for arm in ("CS", "Q2"):
    for seed, win in ((43, "1,2,3"), (44, "5,6,7")):
        subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                        "--candidate", f"{R}/runs/{arm}_s{seed}", "--control", f"{R}/runs/B0_s{seed}",
                        "--epochs", win, "--data", str(R/"dev_data"), "--out", f"{R}/eval/{arm}_s{seed}"], check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                    "--candidate", f"{R}/runs/{arm}_s42", f"{R}/runs/{arm}_s43", f"{R}/runs/{arm}_s44",
                    "--control", f"{R}/runs/B0_s42", f"{R}/runs/B0_s43", f"{R}/runs/B0_s44",
                    "--epochs", "2,3,4", "1,2,3", "5,6,7",
                    "--data", str(R/"dev_data"), "--out", f"{R}/eval/{arm}_3seed"], check=True)

rows = []
for arm in ("CS", "Q2"):
    for tag in ("s42", "s43", "s44", "3seed"):
        p = R/"eval"/f"{arm}_{tag}"/"comparisons.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))
        for book in ("L20", "S10", "LS50"):
            g = c["comparisons"][f"{book}@10"]
            rows.append(dict(arm=arm, seed=tag, book=book, mean_bps=round(g["paired"]["mean_bps"], 1),
                             nw_t=round(g["paired"]["nw_t"], 2),
                             halves=[round(h, 1) for h in g["half_means_bps"]], gate=g["gate"]["passed"]))
pd.DataFrame(rows).to_csv(R/"stage3c_summary.csv", index=False)
for r_ in rows:
    print(r_, flush=True)
print("stage 3c complete", flush=True)
