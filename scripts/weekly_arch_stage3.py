"""Stage-3 serial driver (runbook §1 step 3): promoted-arm seeds + triggered arms.

Seeds 43/44 for the L20-qualifying arms (W20, W80) with B0 per seed; Q2
(triggered by Q0's 52% fixed-batch speedup), C3 (budget allows) and CS (final
single-stock arm).  A1 is NOT triggered (A2 best account +3.4 < +5 bp/wk);
F has no seeds (frozen-window reading +4.5 = INCONCLUSIVE).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable


def train_arm(arm, seed):
    cfg = R / "configs" / f"{arm}_s{seed}.yaml"
    run_dir = R / "runs" / f"{arm}_s{seed}"
    log = R / "logs" / f"{arm}_s{seed}.log"
    print(f"=== train {arm}_s{seed}", flush=True)
    proc = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train",
                           "--cfg", cfg, "--run", run_dir], stdout=open(log, "w", encoding="utf-8"),
                          stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"{arm}_s{seed} training failed; read {log}")
    subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores",
                    "--cfg", cfg, "--run", run_dir], stdout=open(log.with_suffix(".scores.log"), "w", encoding="utf-8"),
                   stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                    "--data", R / "dev_data", "--out", R / "eval" / f"{arm}_s{seed}_epochs"],
                   check=True)


# 1) B0 for the two new seeds (F timing per seed needs these)
train_arm("B0", 43)
train_arm("B0", 44)

# 2) F freeze timing per seed is not needed (F has no seeds); record E* anyway
e_stars = {}
for seed in (43, 44):
    sel = json.loads((R / "eval" / f"B0_s{seed}_epochs" / "epoch_selection.json").read_text(encoding="utf-8"))
    e_stars[seed] = int(sel["best_epoch"])
    print(f"B0_s{seed} E*={sel['best_epoch']} sharpe={sel['best_sharpe']:.3f}", flush=True)
(R / "registry" / "b0_epoch_selection_by_seed.json").write_text(json.dumps(e_stars, indent=1), encoding="utf-8")

# 3) promoted-arm seeds
for arm in ("W20", "W80"):
    for seed in (43, 44):
        train_arm(arm, seed)

# 4) triggered arms at seed 42
for arm in ("Q2", "C3", "CS"):
    train_arm(arm, 42)

print("stage 3 complete", flush=True)
