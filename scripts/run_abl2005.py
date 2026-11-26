"""Serial driver for the abl2005 ablation arms; idempotent per arm."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ARMS = ["abl2005_base", "abl2005_fin2", "abl2005_fin3"]
PY = r"C:/Users/14815/anaconda3/python.exe"

for arm in ARMS:
    out = Path("outputs") / arm
    done = False
    if (out / "metrics.json").exists():
        try:
            done = json.load(open(out / "metrics.json")).get("completed_epochs", 0) >= 15
        except Exception:
            done = False
    if done:
        print(f"[skip] {arm} already complete", flush=True)
        continue
    if out.exists():
        shutil.rmtree(out)
    print(f"[run ] {arm}", flush=True)
    r = subprocess.run([PY, "scripts/run_mvp.py", "--config", f"configs/{arm}.yaml",
                        "--output", str(out)])
    print(f"[done] {arm} exit={r.returncode}", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
print("ALL ARMS COMPLETE", flush=True)
