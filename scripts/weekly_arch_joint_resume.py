"""Resume/finish the CS+P64 joint arm: train only missing seeds, then fuse."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable
for seed in (42, 43, 44):
    cfg, run_dir = R/"configs"/f"JOIN_CS_P64_s{seed}.yaml", R/"runs"/f"JOIN_CS_P64_s{seed}"
    log = R/"logs"/f"JOIN_CS_P64_s{seed}.log"
    if not (run_dir/"dev_scores.parquet").exists():
        if not (run_dir/"metrics.json").exists() or json.loads((run_dir/"metrics.json").read_text()).get("status") != "validation_complete":
            print(f"=== train JOIN_CS_P64_s{seed}", flush=True)
            p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train", "--cfg", cfg,
                                "--run", run_dir], stdout=open(log, "w", encoding="utf-8"),
                               stderr=subprocess.STDOUT)
            if p.returncode: raise SystemExit(f"JOIN seed {seed} failed; read {log}")
        subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores", "--cfg", cfg,
                        "--run", run_dir], stdout=open(log.with_suffix('.scores.log'), 'w', encoding='utf-8'),
                       stderr=subprocess.STDOUT, check=True)
    else:
        print(f"skip JOIN_CS_P64_s{seed} (scores exist)", flush=True)
    if not (R/"eval"/f"JOIN_CS_P64_s{seed}_epochs"/"epoch_selection.json").exists():
        subprocess.run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                        "--data", R/"dev_data", "--out", R/"eval"/f"JOIN_CS_P64_s{seed}_epochs"], check=True)
if not (R/"eval/JOIN_CS_P64_3seed/comparisons.json").exists():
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
