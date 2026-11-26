"""Exploratory lock for POST-HOC history reads of NON-promoted arms.

These reads happened after the promotion decision was frozen (recheck_lock.json,
2026-11-12) and are descriptive only: they never feed selection or promotion.
Every config and per-epoch checkpoint is still hashed so the numbers are
reproducible.
"""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "outputs/weekly_architecture_v1"
WINDOWS = {42: [2, 3, 4], 43: [1, 2, 3], 44: [5, 6, 7]}
W42 = {42: [2, 3, 4]}
WF = {42: [3, 4, 5]}
# (run prefix, windows dict)
ARMS = [
    ("B0", WINDOWS), ("CS", WINDOWS), ("W20", WINDOWS), ("W80", WINDOWS),
    ("P64", WINDOWS), ("Q2", WINDOWS), ("JOIN_CS_P64", WINDOWS),
    ("Q0", W42), ("H32", W42), ("A2", W42), ("G256", W42), ("C3", W42), ("F", WF),
]


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


runs = []
for prefix, windows in ARMS:
    for seed, window in windows.items():
        run = R / "runs" / f"{prefix}_s{seed}"
        cfg = R / "configs" / f"{prefix}_s{seed}.yaml"
        assert cfg.exists() and run.exists(), (cfg, run)
        runs.append(dict(arm=prefix, seed=seed,
                         run=str(run.relative_to(R.parents[1])).replace("\\", "/"),
                         config=str(cfg.relative_to(R.parents[1])).replace("\\", "/"),
                         config_sha256=sha(cfg), epochs=window,
                         checkpoint_sha256={str(e): sha(run / f"epoch_{e}.pt") for e in window}))
lock = dict(
    experiment="weekly_architecture_v1",
    purpose="exploratory post-hoc history reads of non-promoted arms; NOT used for promotion",
    created="2026-11-13",
    promotion_lock="recheck_lock.json (2026-11-12) remains the binding frozen declaration",
    fusion="per-run epoch-window z-score mean -> per-date z; across seeds equal-weight mean",
    runs=runs)
path = R / "recheck_lock_exploratory.json"
path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
print(f"exploratory lock: {len(runs)} runs -> {path}")
