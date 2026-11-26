"""Execute the registered B0/P6 signing and settlement for the first common week."""
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import prospective_p6_short_ranknet as p6
from build_dataset_replay_inputs import execution_tape
from build_dataset_snapshot import build
from build_raw_ak2000 import export
from complementary_books_data import TRAIN
from complementary_books_live import snapshot_inputs


b0 = p6.b0
DAY = p6.FIRST
OUT = p6.OUT / "first_common_week"
UNIVERSE = TRAIN / "universe.csv"
LEGACY_UNIVERSE = b0.ROOT / "data/sw_580_observed_features_2000_fri_path30/universe.csv"


def state(status, **details):
    b0.write(OUT / "state.json", dict(status=status, pid=os.getpid(), checked_at=b0.clock().isoformat(), **details))


def wait_until(when):
    while (remaining := (when - b0.clock()).total_seconds()) > 0:
        time.sleep(min(60, remaining))


def acquire(folder, session, deadline=None):
    marker = folder / "source.json"
    folder.mkdir(parents=True, exist_ok=True)
    while not marker.is_file():
        if deadline is not None and b0.clock() >= deadline:
            raise RuntimeError("Signing window closed before the close inputs arrived")
        try:
            files = snapshot_inputs(folder, DAY, session)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            state("waiting_for_market_data", session=str(session.date()), reason=str(error)[:500])
            wait_until(b0.clock() + pd.Timedelta(minutes=10 if deadline is not None else 60))
        else:
            b0.write(marker, dict(session=str(session.date()), fetched_at=b0.clock().isoformat(),
                                  files={name: b0.sha256(folder / name) for name in files}))
    frozen = b0.read(marker)
    assert frozen["session"] == str(session.date())
    assert all(b0.sha256(folder / name) == h for name, h in frozen["files"].items())


def q1_snapshot(folder, cutoff):
    q1 = folder / "q1"
    if not q1.exists():
        build(folder / "raw.parquet", folder / "hfq.parquet", UNIVERSE, b0.CALENDAR, str(cutoff.date()), q1)
    manifest = b0.snapshot(q1)
    assert pd.Timestamp(manifest["end_exclusive"]).tz_localize(None) == cutoff
    for name in ("raw.parquet", "hfq.parquet"):
        path = folder / name
        assert manifest["sources"][str(path)] == b0.sha256(path)
    return q1


def sign_week(close):
    folder = OUT / "close_inputs"
    q1 = q1_snapshot(folder, DAY + pd.Timedelta(days=1))
    legacy = folder / "legacy"
    if not legacy.exists():
        daily = folder / "legacy_daily"
        export(folder / "raw.parquet", folder / "hfq.parquet", daily, close.tz_localize(None).normalize())
        start = "2000-01-07"
        weeks = len(pd.date_range(start, DAY, freq="W-FRI"))
        subprocess.run([sys.executable, "-u", "scripts/prepare_hierarchy_580_mon.py",
                        "--freq", "W-FRI", "--start", start, "--n-weeks", str(weeks),
                        "--valid-start", "939", "--path-set", "path6", "--out", str(legacy),
                        "--raw-dir", str(daily), "--raw-only", "--cutoff", str(DAY.date()),
                        "--universe", str(LEGACY_UNIVERSE)], cwd=b0.ROOT, check=True)
    b0_path = b0.OUT / "signed" / f"{DAY.date()}.json"
    if not b0_path.exists():
        b0.sign(DAY, q1, legacy)
    p6_path = p6.OUT / "signed" / f"{DAY.date()}.json"
    if not p6_path.exists():
        p6.sign(DAY, q1)
    archive, reference = p6.existing_b0(DAY)
    record = b0.read(p6_path)
    assert record["b0_sha256"] == b0.sha256(archive) and record["lock_sha256"] == b0.sha256(p6.LOCK)
    assert record["q1_sha256"] == b0.sha256(q1 / "manifest.json")
    assert record["logit"] == reference["logit"] and record["first_short"] == reference["first_short"]
    assert pd.Timestamp(record["signed_at"]) < pd.Timestamp(record["entry"])
    return archive, p6_path


def replay_inputs(folder, q1, cutoff):
    tape = folder / "raw_open.parquet"
    keep = [("date", "<", cutoff), ("date", ">=", pd.Timestamp("2017-10-01"))]
    columns = ["date", "symbol", "open", "close"]
    if not tape.exists():
        raw = pd.read_parquet(folder / "raw.parquet", columns=[*columns, "volume"], filters=keep)
        hfq = pd.read_parquet(folder / "hfq.parquet", columns=columns, filters=keep)
        symbols = pd.read_csv(q1 / "universe.csv").symbol
        calendar = pd.DatetimeIndex(pd.read_parquet(b0.CALENDAR).trade_date)
        b0.parquet(tape, execution_tape(raw[raw.symbol.isin(symbols)], hfq[hfq.symbol.isin(symbols)], calendar, cutoff))
    path = folder / "eligibility.parquet"
    if not path.exists():
        keys = pd.read_parquet(q1 / "weekly.parquet", columns=["date", "symbol"],
                               filters=[("date", ">=", pd.Timestamp("2021-01-08"))])
        b0.parquet(path, b0.eligibility(keys, b0.read_short_snapshots(cutoff)))
    return tape


def comparison(folder):
    complete = b0.read(folder / "complete.json")
    assert complete["dates"] == [str(DAY.date())] and complete["weekly_rows"] == 48
    assert all(b0.sha256(folder / name) == h for name, h in complete["files"].items())
    data = pd.read_csv(folder / "performance.csv")
    assert len(data) == 48 and not data.duplicated(["family", "seed", "arm", "fee"]).any()
    assert set(data.seed) == {43, 44, 45, 46} and set(data.fee) == {10, 30}
    same_arm = "ALWAYS_NEW" if complete["first_short"] else "ORIGINAL"
    matched = data.pivot(index=["family", "seed", "fee"], columns="arm", values=["net_pct", "mdd_pct"])
    np.testing.assert_allclose(matched.xs("FIRST_SHORT", axis=1, level=1),
                               matched.xs(same_arm, axis=1, level=1), atol=1e-12, rtol=0)
    avg = data.groupby(["family", "fee", "arm"])[["net_pct", "mdd_pct"]].mean().unstack("arm")
    for metric in ("net_pct", "mdd_pct"):
        for arm in ("ORIGINAL", "ALWAYS_NEW"):
            avg[(f"{metric}_delta_pp", arm)] = avg[metric, "FIRST_SHORT"] - avg[metric, arm]
    avg.columns = ["_".join(col) for col in avg.columns]
    avg.to_csv(OUT / "comparison.csv")


def run():
    p6.verify()
    close, entry, exit_at = b0.schedule(DAY)
    mature = exit_at.normalize() + pd.Timedelta(hours=18)
    archive = p6.OUT / f"settled_{DAY.date()}"
    signed = p6.OUT / "signed" / f"{DAY.date()}.json"
    if not signed.exists():
        state("waiting_for_close", close=close.isoformat(), deadline=entry.isoformat())
        wait_until(close.normalize() + pd.Timedelta(hours=19, minutes=55))
        acquire(OUT / "close_inputs", close, entry)
    state("signing", date=str(DAY.date()))
    b0_path, p6_path = sign_week(close)
    state("waiting_for_maturity", mature=mature.isoformat(), b0=str(b0_path), p6=str(p6_path))
    wait_until(mature + pd.Timedelta(seconds=1))
    if not (archive / "complete.json").exists():
        folder = OUT / "exit_inputs"
        acquire(folder, exit_at)
        state("settling", exit=exit_at.isoformat())
        cutoff = exit_at.tz_localize(None).normalize() + pd.Timedelta(days=1)
        q1 = q1_snapshot(folder, cutoff)
        p6.settle(q1, replay_inputs(folder, q1, cutoff), False)
    comparison(archive)
    state("complete", settlement=str(archive), comparison=str(OUT / "comparison.csv"))


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    try:
        run()
    except Exception as exc:
        state("failed", reason=repr(exc))
        raise
