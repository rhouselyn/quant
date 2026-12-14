"""Extend the signed B0-only weight change through six mature mixed-book weeks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pure_sleeve_study as pure
import weekly_policy_study as study
from audit_b0_long_transfer import FEES, MEASURES, account
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "outputs/hybrid_weight_bridge_v1/a001"
B0 = ROOT / "outputs/b0_weight_extension_v1/a002"
P6 = ROOT / "outputs/p6_reference_extension_v1/a002"
EVIDENCE = ROOT / "docs/evidence/20261204_b0_long_transfer/acceptance.json"
PROTOCOL = ROOT / "docs/research_20261204_b0_long_transfer_extension_protocol.md"
ADDED = pd.date_range("2026-10-16", "2026-11-20", freq="W-FRI")


def checked(root, file, **kwargs):
    p = root / file
    assert sha(p) == pure.read(root / "complete.json")["files"][file]
    return pd.read_csv(p, **kwargs) if file.endswith(".csv") else pd.read_parquet(p, **kwargs)


def prefix_inputs():
    assert sha(BRIDGE / "complete.json") == pure.read(EVIDENCE)["source_complete"]
    w = checked(BRIDGE, "test_weeks.parquet", filters=[("arm", "=", "BASE")])
    e = checked(BRIDGE, "test_events.parquet")
    base = e[e.arm.eq("BASE")]
    candidate = pd.concat([base[base.side.eq(-1)], e[e.arm.eq("BOTH_WEIGHTS") & e.side.eq(1)]], ignore_index=True)
    return w, base, candidate


def added_inputs():
    sign = checked(P6, "signals.csv", parse_dates=["date"]).set_index("date").fixed_5
    assert sign.loc[ADDED].notna().all()
    long_days, short_days = (ADDED[sign.loc[ADDED] > 0], ADDED[sign.loc[ADDED] <= 0])
    w = checked(P6, "weeks.parquet")
    e = checked(P6, "events.parquet")
    shorts = e[e.date.isin(short_days)]
    assert shorts.side.eq(-1).all() and shorts.groupby("date").size().eq(10).all()
    assert pd.DatetimeIndex(sorted(shorts.date.unique())).equals(short_days)
    b0 = checked(B0, "events.parquet", filters=[("date", "in", list(long_days))])
    assert b0.side.eq(1).all() and b0.groupby(["arm", "date"]).size().eq(20).all()
    assert pd.DatetimeIndex(sorted(b0.date.unique())).equals(long_days)
    old, new = (b0[b0.arm.eq(a)].set_index(["date", "symbol"]).sort_index() for a in ("B0", "TAIL40"))
    assert old.index.equals(new.index)
    np.testing.assert_array_equal(old.filled.gt(0), new.filled.gt(0))
    np.testing.assert_array_equal(old.asset_r, new.asset_r)
    for target in (old, new):
        np.testing.assert_allclose(target.groupby("date").desired.sum(), 1, atol=1e-12, rtol=0)
    a, b = (pd.concat([t.reset_index(), shorts], ignore_index=True) for t in (old, new))
    return w[w.date.isin(ADDED)], a, b, sign.loc[ADDED]


def preflight():
    a, b = prefix_inputs(), added_inputs()
    assert a[0].date.nunique() == 295 and b[0].date.nunique() == 6
    assert a[0].date.max() < b[0].date.min()
    pure.dump(OUT / "ready.json", dict(b0=sha(B0 / "complete.json"), p6=sha(P6 / "complete.json"),
                                      bridge=sha(BRIDGE / "complete.json"), long_weeks=int(b[3].gt(0).sum())))


def replay():
    from rank_risk_parent import independently_calculated, paired

    signed = pure.read(OUT / "ready.json")
    for name, root in (("b0", B0), ("p6", P6), ("bridge", BRIDGE)):
        assert sha(root / "complete.json") == signed[name]
    w0, old0, new0 = prefix_inputs()
    w1, old1, new1, sign = added_inputs()
    clocks = pd.concat([w0, w1], ignore_index=True)
    history = pd.DataFrame(pure.read(EVIDENCE)["metrics"]).query('phase == "test" and period == "all"')
    outcomes, stats, errors = [], [], []
    for fee in FEES:
        calendar = clocks[clocks.fee.eq(fee)].set_index("date")[["entry_at", "exit_at"]]
        assert not calendar.index.has_duplicates and calendar.index.is_monotonic_increasing
        np.testing.assert_array_equal(calendar.exit_at.iloc[:-1], calendar.entry_at.iloc[1:])
        a, b = (account(calendar, pd.concat(tape, ignore_index=True), fee) for tape in ((old0, old1), (new0, new1)))
        preceding = w0[w0.fee.eq(fee)].set_index("date")[list(MEASURES)]
        restored = a.loc[preceding.index, list(MEASURES)]
        error = np.abs(restored - preceding).to_numpy().max()
        assert error < 1e-12
        errors.append(float(error))
        for arm, book in (("BASE", a), ("LONG_WEIGHTS", b)):
            reference = history.loc[history.fee.eq(fee) & history.arm.eq(arm)].iloc[0]
            old_stats = independently_calculated(book.iloc[:295])
            np.testing.assert_allclose(list(old_stats.values()), reference[list(old_stats)].to_numpy(float), atol=1e-12, rtol=0)
            outcomes.append(book.assign(fee=fee, arm=arm))
            for period, rows in (("all", book), ("added6", book.loc[ADDED])):
                p = paired(rows.net.to_numpy(), a.loc[rows.index].net.to_numpy()) if period == "all" else {}
                stats.append(dict(arm=arm, fee=fee, period=period, weeks=len(rows), weekly_bps=rows.net.mean() * 1e4,
                                  **independently_calculated(rows), **p))
    weekly = pd.concat(outcomes).reset_index()
    sides = pd.Series(np.where(sign > 0, 1, -1), index=sign.index)
    weekly["added_direction"] = weekly.date.map(sides)
    p = OUT / "weeks.parquet"
    save(p, lambda q: weekly.to_parquet(q, index=False))
    pure.dump(OUT / "complete.json", dict(input_receipts=signed, summary=stats, older_baseline_max_error=max(errors),
                                        files={p.name: sha(p)}))


def publish():
    helper_files = [ROOT / "scripts" / n for n in ("audit_b0_long_transfer.py", "audit_weekly_event_batch.py")]
    helper_files.extend(BRIDGE / "source" / n for n in ("pure_sleeve_study.py", "rank_risk_parent.py", "run_cross_rank_expert.py"))
    inputs = [EVIDENCE, B0 / "manifest.json", B0 / "jobs.json", BRIDGE / "complete.json", P6 / "complete.json"]
    inputs.extend(BRIDGE / n for n in ("test_weeks.parquet", "test_events.parquet"))
    inputs.extend(P6 / n for n in ("signals.csv", "weeks.parquet", "events.parquet"))
    study.publish("b0_long_transfer_extension", "a001", Path(__file__), PROTOCOL, helper_files, inputs,
                  {"preflight": ["ready.json"], "replay": ["complete.json", "weeks.parquet"]},
                  prerequisite=["b0_weight_extension_a002_replay", "p6_reference_extension_a002_replay",
                                "hybrid_weight_bridge_a001_history"])


if __name__ == "__main__":
    {"publish": publish, "preflight": preflight, "replay": replay}[sys.argv[1]]()
