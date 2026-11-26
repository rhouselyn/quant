"""§7.1.2 joint architecture training for the two three-seed-confirmed arms:
CS (cross-sectional summaries) + P64 (weekly projection residual), merged YAML,
trained from random init, three seeds, per-seed window selection then fusion."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable
for seed in (42, 43, 44):
    cfg, run_dir = R/"configs"/f"JOIN_CS_P64_s{seed}.yaml", R/"runs"/f"JOIN_CS_P64_s{seed}"
    log = R/"logs"/f"JOIN_CS_P64_s{seed}.log"
    print(f"=== train JOIN_CS_P64_s{seed}", flush=True)
    p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train", "--cfg", cfg,
                        "--run", run_dir], stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    if p.returncode: raise SystemExit(f"JOIN seed {seed} failed; read {log}")
    subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores", "--cfg", cfg, "--run", run_dir],
                   stdout=open(log.with_suffix('.scores.log'), 'w', encoding='utf-8'),
                   stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                    "--data", R/"dev_data", "--out", R/"eval"/f"JOIN_CS_P64_s{seed}_epochs"], check=True)
subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                "--candidate", f"{R}/runs/JOIN_CS_P64_s42", f"{R}/runs/JOIN_CS_P64_s43", f"{R}/runs/JOIN_CS_P64_s44",
                "--control", f"{R}/runs/B0_s42", f"{R}/runs/B0_s43", f"{R}/runs/B0_s44",
                "--epochs", "2,3,4", "1,2,3", "5,6,7", "--data", str(R/"dev_data"),
                "--out", f"{R}/eval/JOIN_CS_P64_3seed"], check=True)
c = json.loads((R/"eval/JOIN_CS_P64_3seed/comparisons.json").read_text(encoding="utf-8"))
for book in ("L20", "S10", "LS50"):
    g = c["comparisons"][f"{book}@10"]
    print("JOIN 3seed", book, 'mean %.1f t %.2f halves %s gate %s' % (
        g["paired"]["mean_bps"], g["paired"]["nw_t"],
        [round(h,1) for h in g["half_means_bps"]], g["gate"]["passed"]), flush=True)
print("joint complete", flush=True)
