"""Reconcile the standalone B0 long improvement with the frozen mixed book."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import digest

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "outputs/hybrid_weight_bridge_v1/a001"
RECEIPT = ROOT / "docs/evidence/20261204_hybrid_weight_bridge/acceptance.json"
OUT = ROOT / "docs/evidence/20261204_b0_long_transfer/acceptance.json"
PROTOCOL = ROOT / "docs/research_20261204_b0_long_transfer_protocol.md"
MEASURES = ("net", "gross_ret", "turnover", "borrow_cost", "trading_cost", "long_w", "short_w")
FEES = {10: .0835, 30: .12}


def account(schedule, events, fee):
    prior = {}
    records = []
    by_date = {d: list(g.itertuples(index=False)) for d, g in events.groupby("date")}
    for d, clock in schedule.iterrows():
        current = {(e.side, e.symbol): e.filled for e in by_date.get(d, ()) if e.filled > 0}
        change = {(e.side, e.symbol): e.asset_r if np.isfinite(e.asset_r) else 0.
                  for e in by_date.get(d, ()) if e.filled > 0}
        turnover = sum(abs(current.get(k, 0.) - prior.get(k, 0.)) for k in sorted(current.keys() | prior.keys()))
        gross = sum(k[0] * current[k] * change[k] for k in sorted(current))
        long = sum(w for k, w in current.items() if k[0] == 1)
        short = sum(w for k, w in current.items() if k[0] == -1)
        days = (clock.exit_at - clock.entry_at).total_seconds() / 86400
        borrow = short * FEES[fee] * days / 365
        trading = turnover * fee / 10000
        net = gross - borrow - trading
        assert net > -1 and long + short <= 1 + 1e-12
        prior = {k: v * (1 + change[k]) / (1 + net) for k, v in current.items()}
        records.append((net, gross, turnover, borrow, trading, long, short))
    return schedule.join(pd.DataFrame(records, columns=MEASURES, index=schedule.index))


def rebuild(phase, hashes):
    files = {k: BATCH / f"{phase}_{k}.parquet" for k in ("weeks", "events")}
    side_file = BATCH / f"{phase}_decisions.csv"
    assert all(digest(p) == hashes[p.name] for p in [*files.values(), side_file])
    direction = pd.read_csv(side_file, parse_dates=["date"]).query('arm == "BOTH_WEIGHTS"').set_index("date").side
    weeks, events = (pd.read_parquet(p) for p in files.values())
    expected = {a: weeks[weeks.arm.eq(a)] for a in ("BASE", "BOTH_WEIGHTS", "LONG_WEIGHTS")}
    assert not events.duplicated(["arm", "date", "side", "symbol"]).any()
    old, both = (events[events.arm.eq(k)] for k in ("BASE", "BOTH_WEIGHTS"))
    for group in (old, both):
        assert group.side.eq(group.date.map(direction)).all()
        assert group.desired.gt(0).all() and (group.filled.eq(0) | group.filled.eq(group.desired)).all()
    a, b = (g[g.side.eq(1)].set_index(["date", "symbol"]).sort_index() for g in (old, both))
    assert a.index.equals(b.index)
    np.testing.assert_array_equal(a.filled.gt(0), b.filled.gt(0))
    np.testing.assert_array_equal(a.asset_r, b.asset_r)
    np.testing.assert_allclose(a.groupby("date").desired.sum(), b.groupby("date").desired.sum(), atol=1e-12, rtol=0)
    long_only = pd.concat([old[old.side.eq(-1)], both[both.side.eq(1)]], ignore_index=True)
    outcomes, errors, checked = {}, [], 0
    for fee in FEES:
        schedule = expected["BASE"].query("fee == @fee").set_index("date")[["entry_at", "exit_at"]]
        assert schedule.index.is_monotonic_increasing and schedule.index.equals(direction.index)
        assert len(schedule) == (153 if phase == "validation" else 295)
        for arm, tape in (("BASE", old), ("BOTH_WEIGHTS", both), ("LONG_WEIGHTS", long_only)):
            w = account(schedule, tape, fee)
            original = expected[arm].query("fee == @fee").set_index("date")
            if not original.empty:
                assert original.index.equals(w.index)
                err = np.abs(w[list(MEASURES)] - original[list(MEASURES)]).to_numpy().max()
                assert err < 1e-12, (phase, fee, arm, err)
                checked += len(w)
                errors.append(float(err))
            outcomes[fee, arm] = w
    return outcomes, max(errors), checked, direction


def main():
    os.environ.setdefault("QUANT_PROJECT_ROOT", str(ROOT))
    sys.path.insert(0, str(BATCH / "source"))
    from rank_risk_parent import independently_calculated, paired

    verified = json.loads(RECEIPT.read_text(encoding="utf8"))
    assert digest(BATCH / "complete.json") == verified["complete_sha"]
    assert digest(BATCH / "manifest.json") == verified["manifest_sha"]
    assert verified["selection"]["selected"] == "BOTH_WEIGHTS"
    assert "LONG_WEIGHTS" in verified["selection"]["eligible"]
    sums, effects, errors, counts = [], [], [], []
    for phase in ("validation", "test"):
        outcome, maximum, checked, direction = rebuild(phase, verified["result"]["files"])
        counts.append(checked)
        errors.append(maximum)
        for fee in FEES:
            old, new = (outcome[fee, arm] for arm in ("BASE", "LONG_WEIGHTS"))
            for label, index in (("all", old.index), ("through2025", old.index[old.index.year <= 2025])):
                base, long = (g.loc[index] for g in (old, new))
                for arm, w in (("BASE", base), ("LONG_WEIGHTS", long)):
                    sums.append(dict(phase=phase, period=label, fee=fee, arm=arm, weeks=len(w),
                                     weekly_bps=w.net.mean() * 1e4, **independently_calculated(w),
                                     **paired(w.net.to_numpy(), base.net.to_numpy())))
            for side, dates in direction[direction.ne(0)].groupby(direction):
                a, b = (g.loc[dates.index, list(MEASURES)] for g in (old, new))
                effects.append(dict(phase=phase, fee=fee, side=int(side), weeks=len(a),
                                    **((b - a).mean() * 1e4).to_dict()))
    payload = dict(source_acceptance=digest(RECEIPT), source_complete=verified["complete_sha"],
                   source_manifest=verified["manifest_sha"], protocol=digest(PROTOCOL), code=digest(Path(__file__)),
                   checked_rows=sum(counts), max_error=max(errors), metrics=sums, attribution_bps=effects)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    extracted = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if OUT.exists():
        assert OUT.read_text(encoding="utf8") == extracted
    else:
        pending = OUT.with_suffix(".tmp")
        pending.write_text(extracted, encoding="utf8")
        pending.replace(OUT)
    columns = ["phase", "fee", "arm", "cagr", "weekly_bps", "max_drawdown", "sharpe", "mean_lo_bps", "mean_hi_bps"]
    table = pd.DataFrame(sums).query('period == "all"')
    print(table[columns].round(6).to_string(index=False))
    print(f"Reconstructed {sum(counts)} checked rows, max error {max(errors):.3g}")


if __name__ == "__main__":
    main()
