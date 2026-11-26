"""Serial driver for the abl2000 ablation arms (canonical monopen recipe)."""
import subprocess
import sys

ARMS = ["abl2000_base", "abl2000_fin2", "abl2000_fin3"]
PY = sys.executable

for arm in ARMS:
    print(f"[run ] {arm}", flush=True)
    r = subprocess.run([PY, "scripts/run_monopen_arm.py",
                        "--config", f"configs/{arm}.yaml",
                        "--run", arm, "--seed", "42", "--no-browser"])
    print(f"[done] {arm} exit={r.returncode}", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
print("ALL ARMS COMPLETE", flush=True)
