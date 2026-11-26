"""recheck_lock.json for the promoted CS arm (runbook §8.1).

Locks configs, per-seed epoch windows, checkpoint hashes and the fusion rule
BEFORE any historical reading.  The route deployment (B0 long + CS short) has
its own entry with both parents' checkpoints.
"""
import hashlib
import json
from pathlib import Path

import yaml

R = Path(__file__).resolve().parents[1] / "outputs/weekly_architecture_v1"
WINDOWS = {42: [2, 3, 4], 43: [1, 2, 3], 44: [5, 6, 7]}
ARMS = ("B0", "CS")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


runs = []
for arm in ARMS:
    for seed, window in WINDOWS.items():
        run = R / "runs" / f"{arm}_s{seed}"
        cfg_path = R / "configs" / f"{arm}_s{seed}.yaml"
        runs.append(dict(
            arm=arm, seed=seed, run=str(run.relative_to(R.parents[1])).replace("\\", "/"),
            config=str(cfg_path.relative_to(R.parents[1])).replace("\\", "/"),
            config_sha256=sha(cfg_path),
            epochs=window,
            checkpoint_sha256={str(e): sha(run / f"epoch_{e}.pt") for e in window}))
lock = dict(
    experiment="weekly_architecture_v1",
    created="2026-11-12",
    frozen_before_history=True,
    fusion="per-run epoch-window z-score mean -> per-date z; across seeds equal-weight "
           "mean of standard scores -> per-date z",
    windows=WINDOWS,
    accounts=["S10", "LS50"],
    costs=dict(main_bps=10.0, stress_bps=30.0, borrow_ann=0.08),
    coverage=dict(short_lists="SZ data/margin_eligibility (meta.szse_date, rq) and SH "
                             "data/margin_eligibility_sse_short (snap, codes), latest snapshot "
                             "strictly before the decision anchor, venue separated",
                  liquidity="amount rank pct > 0.6 among finite positive amounts",
                  conflicts="planned longs excluded from the short pool"),
    arms=dict(
        CS=dict(changes={"cross_summary": True},
                qualifying_accounts=["S10", "LS50"],
                dev_evidence="S10 +44.5bp t=1.84 (3/3 seeds positive); LS50 +15.0bp t=1.09"),
        B0=dict(changes={}, role="matched control and route long leg")),
    route=dict(name="B0long_CSshort",
               description="long leg = B0 3-seed fused scores, short leg = CS 3-seed fused scores",
               parents=["B0", "CS"],
               dev_evidence="LS50 +22.2bp t=1.84 vs B0/B0; +7.3bp vs CS/CS"),
    history=dict(
        first_anchor="2021-01-08",
        last_scored_anchor="full cache last anchor minus two weeks",
        config_rule="dev config copied with cache/market/universe/n_days switched back to the "
                    "frozen full inputs; train_end, lookback, matched_lookbacks and "
                    "min_train_anchor unchanged; model rebuilt from the locked config",
        prefix_check="arrays() X/available/observed/y/valid_y prefixes must match the dev "
                     "snapshot through index 1093"),
    runs=runs)
path = R / "recheck_lock.json"
path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
print(f"locked {len(runs)} runs -> {path}")
