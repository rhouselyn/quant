"""Serial stage-1/2 driver for the weekly-architecture batch (runbook §1).

Waits for B0_s42, then: B0 scores -> epoch selection -> A2 dose pre-check ->
generate A2/F configs -> train+scores W20, W80, Q0, H32, P64, G256, A2, F ->
per-arm epoch selection.  Strictly serial (single-GPU rule).  Stops on the
first failed train so the failure is read before anything else runs.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable


def run(cmd, log_path=None):
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    started = time.perf_counter()
    handle = open(log_path, "w", encoding="utf-8") if log_path else None
    try:
        proc = subprocess.run([str(c) for c in cmd], stdout=handle or sys.stdout,
                              stderr=subprocess.STDOUT if handle else None)
    finally:
        if handle:
            handle.close()
    wall = time.perf_counter() - started
    print(f"  exit={proc.returncode} wall={wall:.0f}s", flush=True)
    return proc.returncode, wall


def wait_for_run(run_dir, poll=30.0):
    print(f"waiting for {run_dir.name} ...", flush=True)
    while True:
        metrics = run_dir / "metrics.json"
        if metrics.exists():
            status = json.loads(metrics.read_text(encoding="utf-8")).get("status")
            if status == "validation_complete":
                print(f"  {run_dir.name} done", flush=True)
                return
            if status == "failed":
                raise SystemExit(f"{run_dir.name} reported failure")
        time.sleep(poll)


def train_arm(arm, seed=42):
    cfg = R / "configs" / f"{arm}_s{seed}.yaml"
    run_dir = R / "runs" / f"{arm}_s{seed}"
    log = R / "logs" / f"{arm}_s{seed}.log"
    code, wall = run([PY, "-u", "scripts/run_weekly_architecture.py", "train",
                      "--cfg", cfg, "--run", run_dir], log)
    if code != 0:
        raise SystemExit(f"{arm}_s{seed} training failed; read {log}")
    code, _ = run([PY, "-u", "scripts/run_weekly_architecture.py", "scores",
                   "--cfg", cfg, "--run", run_dir], log.with_suffix(".scores.log"))
    if code != 0:
        raise SystemExit(f"{arm}_s{seed} score export failed")
    code, _ = run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                   "--data", R / "dev_data", "--out", R / "eval" / f"{arm}_s{seed}_epochs"])
    if code != 0:
        raise SystemExit(f"{arm}_s{seed} epoch selection failed")


# 1) wait for the already-running B0_s42
wait_for_run(R / "runs/B0_s42")

# 2) B0 scores + epoch selection
run([PY, "-u", "scripts/run_weekly_architecture.py", "scores",
     "--cfg", R / "configs/B0_s42.yaml", "--run", R / "runs/B0_s42"],
    R / "logs/B0_s42.scores.log")
run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", R / "runs/B0_s42",
     "--data", R / "dev_data", "--out", R / "eval/B0_s42_epochs"])
run([PY, "scripts/eval_weekly_architecture.py", "dates",
     "--data", R / "dev_data", "--out", R / "eval"])

# 3) A2 dose pre-check on B0-E1, then write the A2 config
code, _ = run([PY, "scripts/a2_dose_precheck.py"])
if code != 0:
    raise SystemExit("A2 dose pre-check failed")
precheck = json.loads((R / "a2_dose_precheck.json").read_text(encoding="utf-8"))
lam = precheck["clipped_dose"]
import yaml
base = yaml.safe_load((R / "base_dev.yaml").read_text(encoding="utf-8"))
a2 = dict(base, next_latent_width=64, next_latent_start=2, next_latent_lambda=lam)
(R / "configs/A2_s42.yaml").write_text(yaml.safe_dump(a2, sort_keys=False), encoding="utf-8")

# 4) F timing from B0's inner-window epoch selection
sel = json.loads((R / "eval/B0_s42_epochs/epoch_selection.json").read_text(encoding="utf-8"))
e_star = int(sel["best_epoch"])
freeze_after = max(1, e_star - 1)
f_cfg = dict(base, freeze_input_after_epoch=freeze_after)
(R / "configs/F_s42.yaml").write_text(yaml.safe_dump(f_cfg, sort_keys=False), encoding="utf-8")
print(f"B0 E*={e_star} -> F freeze_after={freeze_after}", flush=True)

# 5) remaining arms, serially (runbook order: stage 1 then stage 2)
for arm in ["W20", "W80", "Q0", "H32", "P64", "G256", "A2", "F"]:
    train_arm(arm)

print("stage 1+2 complete", flush=True)
