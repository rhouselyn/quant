"""P64 seeds 43/44 + fused comparison (S10 single-seed gate passed +5.6bp)."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs/weekly_architecture_v1"
PY = sys.executable
for seed in (43, 44):
    cfg, run_dir = R/"configs"/f"P64_s{seed}.yaml", R/"runs"/f"P64_s{seed}"
    log = R/"logs"/f"P64_s{seed}.log"
    print(f"=== train P64_s{seed}", flush=True)
    p = subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "train", "--cfg", cfg,
                        "--run", run_dir], stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    if p.returncode: raise SystemExit(f"P64_s{seed} failed; read {log}")
    subprocess.run([PY, "-u", "scripts/run_weekly_architecture.py", "scores", "--cfg", cfg, "--run", run_dir],
                   stdout=open(log.with_suffix('.scores.log'), 'w', encoding='utf-8'),
                   stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "epochs", "--run", run_dir,
                    "--data", R/"dev_data", "--out", R/"eval"/f"P64_s{seed}_epochs"], check=True)
for seed, win in ((43, "1,2,3"), (44, "5,6,7")):
    subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare", "--candidate", f"{R}/runs/P64_s{seed}",
                    "--control", f"{R}/runs/B0_s{seed}", "--epochs", win, "--data", str(R/"dev_data"),
                    "--out", f"{R}/eval/P64_s{seed}"], check=True)
subprocess.run([PY, "scripts/eval_weekly_architecture.py", "compare",
                "--candidate", f"{R}/runs/P64_s42", f"{R}/runs/P64_s43", f"{R}/runs/P64_s44",
                "--control", f"{R}/runs/B0_s42", f"{R}/runs/B0_s43", f"{R}/runs/B0_s44",
                "--epochs", "2,3,4", "1,2,3", "5,6,7", "--data", str(R/"dev_data"),
                "--out", f"{R}/eval/P64_3seed"], check=True)
row = {}
for tag in ("s42", "s43", "s44", "3seed"):
    p = R/"eval"/f"P64_{tag}"/"comparisons.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    for book in ("L20", "S10", "LS50"):
        g = c["comparisons"][f"{book}@10"]
        print(tag, book, 'mean %.1f t %.2f halves %s gate %s' % (
            g["paired"]["mean_bps"], g["paired"]["nw_t"],
            [round(h,1) for h in g["half_means_bps"]], g["gate"]["passed"]), flush=True)
print("P64 seeds complete", flush=True)
