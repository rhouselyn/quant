"""Stage-4/5 driver: combinations for promoted arms, natural-coverage recheck,
then acceptance artifacts.  Run after stage3b_summary.csv exists.

Combination policy (runbook §7): only arms with three-seed confirmation enter
the pool.  W20 and W80 are the same factor axis (sequence length) and mutually
exclusive for JOINT training, so their pairwise combination is the allowed
score blend z((z_A+z_B)/2); the eval script reports B0/A/B/AB + interaction.
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable

summary = pd.read_csv(R / "stage3b_summary.csv")
fused = summary[(summary.seed == "3seed") & (summary.get("book", "L20") == "L20")]
promoted = sorted(set(fused.loc[fused.gate.astype(bool), "arm"]))
print("three-seed confirmed arms:", promoted, flush=True)

# ---- stage 4: pairwise blend of promoted arms -------------------------------
if len(promoted) >= 2:
    a, b = promoted[0], promoted[1]
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "combine",
                    "--parents", f"{R}/runs/{a}_s42", f"{R}/runs/{b}_s42",
                    "--control", f"{R}/runs/B0_s42",
                    "--method", "blend", "--epochs", "2,3,4",
                    "--data", str(R / "dev_data"), "--out", f"{R}/eval/combo_{a}_{b}_s42"],
                   check=True)
    print(f"pairwise blend {a}+{b} (seed42 dev gate) written", flush=True)
else:
    (R / "registry" / "combination_note.json").write_text(json.dumps(
        dict(promoted=promoted,
             reason="fewer than two three-seed-confirmed arms; §7 enumeration is empty",
             timestamp="2026-11-12")), encoding="utf-8")

# ---- natural-coverage recheck for a W winner (runbook §2.1) -----------------
# Re-train the winner with the ORIGINAL 40-week training window restored and its
# own natural threshold, against a 40-week natural-threshold B0 control.
def natural_cfg(arm, lookback, min_hist, seed=42):
    cfg = yaml.safe_load((R / "base_dev.yaml").read_text(encoding="utf-8"))
    cfg.pop("matched_lookbacks", None)
    cfg.pop("min_train_anchor", None)
    cfg.update(seed=seed, lookback=lookback, context_lengths=[lookback],
               min_history_weeks=min_hist)
    return cfg


if promoted:
    winner = promoted[0]
    lb = 20 if winner == "W20" else 80
    mh = 16 if winner == "W20" else 64
    for arm, cfg in (("WnB0", natural_cfg("WnB0", 40, 32)),
                     (f"Wn{winner}", natural_cfg(f"Wn{winner}", lb, mh))):
        path = R / "configs" / f"{arm}_s42.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        run_dir = R / "runs" / f"{arm}_s42"
        if not run_dir.exists():
            subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train",
                            "--cfg", path, "--run", run_dir],
                           stdout=open(R / "logs" / f"{arm}_s42.log", "w", encoding="utf-8"),
                           stderr=subprocess.STDOUT, check=True)
            subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores",
                            "--cfg", path, "--run", run_dir],
                           stdout=open(R / "logs" / f"{arm}_s42.scores.log", "w", encoding="utf-8"),
                           stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                    "--candidate", f"{R}/runs/Wn{winner}_s42",
                    "--control", f"{R}/runs/WnB0_s42",
                    "--epochs", "2", "3", "4", "--data", str(R / "dev_data"),
                    "--out", f"{R}/eval/Wn{winner}_natural"], check=True)
    print(f"natural-coverage recheck for {winner} written", flush=True)
else:
    (R / "registry" / "natural_coverage_note.json").write_text(json.dumps(
        dict(skipped=True, reason="no promoted W arm")), encoding="utf-8")

print("stage 4 complete", flush=True)
