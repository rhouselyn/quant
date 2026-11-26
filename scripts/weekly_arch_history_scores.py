"""History score export for every locked run (runbook §8.2), strictly serial."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable
fails = []
for arm in ("B0", "CS"):
    for seed in (42, 43, 44):
        run = R / "runs" / f"{arm}_s{seed}"
        out = R / "eval" / f"history_{arm}_s{seed}"
        if (out / "history_scores.parquet").exists():
            print(f"skip {arm}_s{seed}"); continue
        log = R / "logs" / f"history_{arm}_s{seed}.log"
        print(f"=== history-scores {arm}_s{seed}", flush=True)
        p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "history-scores",
                            "--cfg", str(R / "configs" / f"{arm}_s{seed}.yaml"),
                            "--run", str(run), "--lock", str(R / "recheck_lock.json"),
                            "--out", str(out)],
                           stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        if p.returncode:
            fails.append(f"{arm}_s{seed}")
            print(f"FAILED {arm}_s{seed}; see {log}", flush=True)
print("fails:", fails)
sys.exit(1 if fails else 0)
