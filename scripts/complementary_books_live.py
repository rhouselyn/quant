"""Archive the first eligible Friday's research forecast from post-close Q1 data."""
import argparse
from datetime import timedelta
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from build_dataset_snapshot import build
from complementary_books_data import B0_EARLY, FINAL, OUT, ROOT, TRAIN, TZ, cfg_for, infer, read, sha256, source_for, write
from complementary_books_models import bce_inputs, logits, make_pools, rank
from complementary_books_report import targets_for

CALENDAR = ROOT / "data/ashare_v2/calendar/sina_trade_dates.parquet"
REMOTE = "tencent-qqbot"
SSH = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12"]


def clock():
    return pd.Timestamp.now(tz=TZ)


def schedule(day):
    calendar = pd.DatetimeIndex(pd.read_parquet(CALENDAR).trade_date)
    week = calendar[(calendar > day - pd.Timedelta(days=7)) & (calendar <= day)]
    assert day.dayofweek == 4 and len(week)
    decision = week[-1].tz_localize(TZ) + pd.Timedelta(hours=15)
    entry = calendar[calendar > day][0].tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30)
    exit_at = calendar[calendar > day + pd.Timedelta(days=7)][0].tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30)
    return decision, entry, exit_at


def snapshot_inputs(folder, day, decision):
    quarter = str(day.to_period("Q"))
    paths = {
        "raw.parquet": "data/akshare_580_daily/daily_raw/daily.parquet",
        "hfq.parquet": "data/akshare_580_daily/daily_hfq/daily.parquet",
        "eligibility.json": f"data/margin_eligibility/{quarter}.json",
    }
    root = "/root/quant/"
    remote_files = [root + path for path in paths.values()]
    reply = subprocess.check_output(["ssh", *SSH, REMOTE, "sha256sum", *remote_files],
                                    text=True, timeout=120)
    remote_hashes = {path: checksum for checksum, path in (line.split() for line in reply.splitlines())}
    for local, remote in zip(paths, remote_files):
        path = folder / local
        target_hash = remote_hashes[remote]
        if not path.exists() or sha256(path) != target_hash:
            temp = path.with_suffix(path.suffix + ".part")
            subprocess.run(["scp", "-q", *SSH, REMOTE + ":" + remote, str(temp)], check=True, timeout=300)
            if sha256(temp) != target_hash:
                raise ValueError("upstream input changed during transfer")
            temp.replace(path)
    for f in ("raw.parquet", "hfq.parquet"):
        bars = pd.read_parquet(folder / f, columns=["date", "symbol"],
                              filters=[("date", "==", decision.tz_localize(None).normalize())])
        if bars.symbol.nunique() < 464:
            raise ValueError(f"{f} has only {bars.symbol.nunique()} fresh symbols on the final session")
    return paths


def shadow_book(date, device):
    from run_complementary_books import load
    day = pd.Timestamp(date)
    decision, entry, exit_at = schedule(day)
    folder = OUT / "shadow" / date
    artifact = folder / "prediction.json"
    if artifact.exists():
        return artifact
    if not (decision <= clock() < entry):
        raise ValueError(f"shadow signing window {decision} <= now < {entry}")
    lock_path = OUT / "validation_lock.json"
    lock = read(lock_path)
    assert all(sha256(Path(k)) == v for k, v in lock["files"].items())
    folder.mkdir(parents=True, exist_ok=True)
    directory = folder / "snapshot"
    paths = snapshot_inputs(folder, day, decision) if not directory.exists() else {
        "raw.parquet": "", "hfq.parquet": "", "eligibility.json": ""}
    if not directory.exists():
        build(folder / "raw.parquet", folder / "hfq.parquet", TRAIN / "universe.csv", CALENDAR,
              str((day + pd.Timedelta(days=1)).date()), directory)
    current = pd.read_parquet(directory / "weekly.parquet",
                             columns=["date", "symbol", "observed"], filters=[("date", "==", day)])
    assert current.observed.sum() >= 464 and current.symbol.nunique() == 580
    elig = read(folder / "eligibility.json")
    dates = [pd.Timestamp(elig["meta"][k]) for k in ("szse_date", "sse_date") if elig["meta"].get(k)]
    assert dates and max(dates) < entry.tz_localize(None).normalize()
    current["short_ok"] = current.symbol.str.split(".").str[0].isin(set(elig["rz"]))
    days = pd.DatetimeIndex([day])
    vec_symbols, _, v = infer(B0_EARLY, directory, days, device, vectors=True)
    predictions = []
    for parent, run in FINAL.items():
        symbols, scores, _ = infer(run, directory, days, device)
        features = cfg_for(run)["feature_names"]
        source = source_for(directory, current, days, symbols, scores, features)
        groups = rank(make_pools(source, features), load(OUT / f"{parent}_selectors.pt"))
        for arm, rows in groups.items():
            pair = rows[0]
            model = load(OUT / f"{parent}_{arm}_bce.pt")
            x = bce_inputs(pair, pd.Index(vec_symbols), v[0])[None]
            values = {k: float(y[0]) for k, y in logits(model, x).items()}
            long, short = targets_for(pair)
            predictions.append(dict(parent=parent, method=arm, longs=long, shorts=short,
                                    direction={k: dict(logit=a, probability_long=float(expit(a)),
                                                       preferred_leg="long" if a > 0 else "short",
                                                       long_share=float(a > 0)) for k, a in values.items()}))
    assert len(predictions) == 10 and clock() < entry
    write(artifact, dict(signed_at=clock().isoformat(), date=date, decision_close=decision.isoformat(),
                         entry=entry.isoformat(), exit_at=exit_at.isoformat(), observed=int(current.observed.sum()),
                         validation_lock_sha256=sha256(lock_path),
                         inputs={k: sha256(folder / k) for k in paths},
                         snapshot_sha256=sha256(directory / "manifest.json"), eligibility=elig["meta"],
                         predictions=predictions))
    return artifact


def wait_for_friday(first):
    day = pd.Timestamp(first)
    while True:
        _, entry, _ = schedule(day)
        # The deployed data refresh is scheduled for Friday 19:45 Shanghai time.
        refresh = day.tz_localize(TZ) + pd.Timedelta(hours=19, minutes=55)
        queue = OUT / "shadow_state.json"
        if clock() < refresh:
            write(queue, dict(status="waiting_for_close_data", date=str(day.date()), after=refresh.isoformat()))
            while clock() < refresh:
                time.sleep(60)
        while clock() < entry:
            if (OUT / "complete.json").exists():
                try:
                    process = subprocess.run([sys.executable, "-u",
                                              str(ROOT / "scripts/run_complementary_books.py"),
                                              "--shadow", str(day.date()), "--device", "cpu"],
                                             cwd=ROOT, check=True, timeout=1800)
                    artifact = OUT / "shadow" / str(day.date()) / "prediction.json"
                    assert process.returncode == 0 and artifact.exists()
                    write(queue, dict(status="complete", date=str(day.date()), artifact=str(artifact)))
                    return
                except (subprocess.SubprocessError, OSError) as error:
                    write(queue, dict(status="retrying", date=str(day.date()), error=repr(error)))
                    time.sleep(180)
            else:
                write(queue, dict(status="waiting_for_models", date=str(day.date())))
                time.sleep(60)
        skipped = OUT / "shadow" / str(day.date()) / "missed_window.json"
        write(skipped, dict(status="missed", cutoff=entry.isoformat(), logged_at=clock().isoformat()))
        day += timedelta(days=7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    wait_for_friday(parser.parse_args().first)
