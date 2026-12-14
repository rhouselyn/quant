"""Verify the standalone and fixed-direction B0 extensions using vectorized fill accounting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_event_batch import digest

ROOT = Path(__file__).resolve().parents[1]
B0 = ROOT / "outputs/b0_weight_extension_v1/a002"
P6 = ROOT / "outputs/p6_reference_extension_v1/a002"
BRIDGE = ROOT / "outputs/hybrid_weight_bridge_v1/a001"
MIXED = ROOT / "outputs/b0_long_transfer_extension_v1/a001"
ADDED = pd.date_range("2026-10-16", "2026-11-20", freq="W-FRI")
ARMS = {"B0": "BASE", "TAIL40": "LONG_WEIGHTS"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked(root, file):
    path = root / file
    assert digest(path) == read(root / "complete.json")["files"][file]
    return pd.read_csv(path, parse_dates=["date"]) if path.suffix == ".csv" else pd.read_parquet(path)


def check_fills(weekly, events):
    assert not events.duplicated(["date", "side", "symbol"]).any()
    assert events.desired.gt(0).all() and (events.filled.eq(0.) | events.filled.eq(events.desired)).all()
    maxerr = 0.
    for fee, group in weekly.groupby("fee"):
        book = group.set_index("date").sort_index()
        positions = events.pivot(index="date", columns=["side", "symbol"], values="filled")
        positions = positions.reindex(book.index).fillna(0.)
        returns = events.pivot(index="date", columns=["side", "symbol"], values="asset_r")
        returns = returns.reindex_like(positions).fillna(0.)
        prior = (positions * (1 + returns)).div(1 + book.net, axis=0).shift(1, fill_value=0.)
        turnover = (positions - prior).abs().sum(axis=1)
        side = positions.columns.get_level_values("side").to_numpy()
        gross = (positions * returns * side).sum(axis=1)
        long = positions.loc[:, side == 1].sum(axis=1)
        short = positions.loc[:, side == -1].sum(axis=1)
        borrow = short * {10: .0835, 30: .12}[fee] * (book.exit_at - book.entry_at).dt.total_seconds() / 86400 / 365
        trading = turnover * fee / 10000
        ledger = pd.DataFrame(dict(net=gross - trading - borrow, gross_ret=gross, turnover=turnover,
                                   trading_cost=trading, borrow_cost=borrow, long_w=long, short_w=short))
        err = np.abs(ledger - book[ledger.columns]).to_numpy().max()
        assert err < 1e-12, (fee, err)
        maxerr = max(maxerr, float(err))
    return maxerr


def recent(weeks):
    rows = []
    for (arm, fee), g in weeks[weeks.date.isin(ADDED)].groupby(["arm", "fee"]):
        w = g.sort_values("date").set_index("date")
        assert w.index.equals(ADDED)
        rows.append(dict(arm=arm, fee=int(fee), compound=float((1 + w.net).prod() - 1),
                         net_bps=float(w.net.mean() * 1e4), gross_bps=float(w.gross_ret.mean() * 1e4),
                         trading_bps=float(w.trading_cost.mean() * 1e4), borrow_bps=float(w.borrow_cost.mean() * 1e4),
                         weeks=dict(zip(w.index.strftime("%Y-%m-%d"), w.net.to_list()))))
    return rows


def frozen_status(root):
    q = ROOT / "outputs/research_worker_v1/queue/state"
    jobs = read(root / "jobs.json")
    for job in jobs:
        state = read(q / (job["id"] + ".json"))
        assert state["state"] == "done" and state.get("exit_codes") == [0] and not state.get("missing_outputs")
    return len(jobs)


def pure_audit():
    e = checked(B0, "events.parquet")
    w = checked(B0, "weeks.parquet")
    assert e.side.eq(1).all() and set(w.arm) == set(ARMS) and len(w) == 1204
    assert e.groupby(["arm", "date"]).size().eq(20).all()
    tape = P6 / "execution.parquet"
    assert digest(tape) == read(P6 / "execution.json")["frame"]
    source = pd.read_parquet(tape, columns=["date", "symbol", "long_entry", "long_r"])
    actual = e[e.date.isin(ADDED)].merge(source, on=["date", "symbol"], validate="many_to_one")
    assert len(actual) == 240
    np.testing.assert_array_equal(actual.long_entry, actual.filled.gt(0))
    np.testing.assert_allclose(actual.long_r.where(actual.long_entry), actual.asset_r, equal_nan=True, atol=1e-12, rtol=0)
    error = max(check_fills(w[w.arm.eq(a)], e[e.arm.eq(a)]) for a in ARMS)
    return dict(complete=digest(B0 / "complete.json"), validated_jobs=frozen_status(B0),
                weekly_rows=len(w), price_checks=len(actual), max_abs_error=error, recent=recent(w))


def mixed_audit():
    previous = checked(BRIDGE, "test_events.parquet")
    truth = checked(P6, "events.parquet")
    p6_sign = checked(P6, "signals.csv").set_index("date").fixed_5.reindex(ADDED)
    assert p6_sign.notna().all()
    longs = ADDED[p6_sign.gt(0)]
    shorts = ADDED[p6_sign.le(0)]
    old_short = previous[(previous.arm == "BASE") & previous.side.eq(-1)]
    new_short = truth[truth.date.isin(shorts)]
    assert new_short.side.eq(-1).all() and new_short.groupby("date").size().eq(10).all()
    b0 = checked(B0, "events.parquet")
    w = checked(MIXED, "weeks.parquet")
    error = 0.
    for pure_arm, mixed_arm in ARMS.items():
        source_arm = "BOTH_WEIGHTS" if pure_arm == "TAIL40" else "BASE"
        old_long = previous[previous.arm.eq(source_arm) & previous.side.eq(1)]
        new_long = b0[b0.arm.eq(pure_arm) & b0.date.isin(longs)]
        portfolio = pd.concat([old_short, new_short, old_long, new_long], ignore_index=True)
        error = max(error, check_fills(w[w.arm.eq(mixed_arm)], portfolio))
    assert len(w) == 1204
    return dict(complete=digest(MIXED / "complete.json"), validated_jobs=frozen_status(MIXED),
                weekly_rows=len(w), max_abs_error=error, long_weeks=len(longs), short_weeks=len(shorts), recent=recent(w))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["pure", "mixed"])
    name = parser.parse_args().study
    result = pure_audit() if name == "pure" else mixed_audit()
    folder = "b0_weight_extension" if name == "pure" else "b0_long_transfer_extension"
    out = ROOT / "docs" / "evidence" / ("20261204_" + folder) / "acceptance.json"
    body = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        assert out.read_text(encoding="utf8") == body
    else:
        pending = out.with_suffix(".tmp")
        pending.write_text(body, encoding="utf8")
        pending.replace(out)
    print(result["weekly_rows"], result["max_abs_error"])
    print(pd.DataFrame(result["recent"]).drop(columns="weeks").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
