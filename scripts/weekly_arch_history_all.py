"""Exploratory history (test-window) score export for EVERY arm.

Only B0/CS were locked; these additional exports are descriptive and are never
used for any selection (documented in the report header).
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs" / "weekly_architecture_v1"
PY = sys.executable
# (run prefix, seed, epoch window).  Seeds 43/44 use their pre-registered
# windows; single-seed arms use seed 42 and their main window (F: [3,4,5]).
ARMS = [
    ("B0", 42, [2, 3, 4]), ("B0", 43, [1, 2, 3]), ("B0", 44, [5, 6, 7]),
    ("W20", 42, [2, 3, 4]), ("W20", 43, [1, 2, 3]), ("W20", 44, [5, 6, 7]),
    ("W80", 42, [2, 3, 4]), ("W80", 43, [1, 2, 3]), ("W80", 44, [5, 6, 7]),
    ("P64", 42, [2, 3, 4]), ("P64", 43, [1, 2, 3]), ("P64", 44, [5, 6, 7]),
    ("Q2", 42, [2, 3, 4]), ("Q2", 43, [1, 2, 3]), ("Q2", 44, [5, 6, 7]),
    ("JOIN_CS_P64", 42, [2, 3, 4]), ("JOIN_CS_P64", 43, [1, 2, 3]), ("JOIN_CS_P64", 44, [5, 6, 7]),
    ("Q0", 42, [2, 3, 4]), ("H32", 42, [2, 3, 4]), ("A2", 42, [2, 3, 4]),
    ("G256", 42, [2, 3, 4]), ("F", 42, [3, 4, 5]), ("C3", 42, [2, 3, 4]),
    ("CS", 43, [1, 2, 3]), ("CS", 44, [5, 6, 7]),
]
for prefix, seed, window in ARMS:
    run = R / "runs" / f"{prefix}_s{seed}"
    out = R / "eval" / f"histall_{prefix}_s{seed}"
    if (out / "history_scores.parquet").exists():
        print(f"skip {prefix}_s{seed}", flush=True); continue
    log = R / "logs" / f"histall_{prefix}_s{seed}.log"
    print(f"=== histall {prefix}_s{seed} epochs {window}", flush=True)
    p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "history-scores",
                        "--cfg", str(R / "configs" / f"{prefix}_s{seed}.yaml"),
                        "--run", str(run), "--out", str(out),
                        "--epochs", *[str(e) for e in window]],
                       stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    if p.returncode:
        print(f"FAILED {prefix}_s{seed}; see {log}", flush=True)
print("history-all export done", flush=True)
