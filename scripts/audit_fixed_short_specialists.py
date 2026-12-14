"""Independently rebuild both fee ledgers and attribute the G05 drawdown."""
import hashlib
import importlib.metadata
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
BATCH = ROOT / "outputs/fixed_short_specialists_v1"
SOURCE = BATCH / "a001"
OUT = BATCH / "audit_a001"
CENTRAL = ROOT / "outputs/research_worker_v1"
BASE = ROOT / "outputs/rank_risk_v1/a005"
ORDERS = ROOT / "outputs/p6_muon_linear_seeds_v1/orders"
FEES = {10: .0835, 30: .12}
COMPONENTS = ("gross_ret", "trading_cost", "borrow_cost")
KEY = ["date", "symbol"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, operation):
    tmp = path.with_name("partial_" + path.name)
    operation(tmp)
    tmp.replace(path)


def note(path, result):
    save(path, lambda tmp: tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8"))


def compare(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11, equal_nan=True, err_msg=label)


def verify_orders(phase, orders, directions, weeks):
    assert not orders.duplicated(["arm", "date", "side", "symbol"]).any()
    assert orders.side.isin([-1, 1]).all()
    assert not directions.duplicated(["arm", "date"]).any()
    assert directions.groupby("date").old_logit.nunique(dropna=False).eq(1).all()
    for name in ("BASE", "G05_FIXED", "DYT_FIXED"):
        d = directions[directions.arm.eq(name)]
        np.testing.assert_array_equal(d.direction.to_numpy(), d.old_logit.to_numpy())
    assert directions.direction.isna().equals(directions.old_logit.isna())

    names = ["long_entry", "short_entry", "long_r", "short_r", "long_close", "short_close",
             "exit_week", "borrow_days", "short_ok", "entry_at", "exit_at"]
    frame = pd.read_parquet(ORDERS / phase / "P6_MUON_SQRELU_linear/L20.parquet", columns=KEY + names)
    frame = frame[frame.date.isin(directions.date)]
    checked = orders.merge(frame, on=KEY, how="left", validate="many_to_one", suffixes=("", "_tape"),
                           indicator=True)
    assert checked._merge.eq("both").all()
    checked = checked.drop(columns="_merge").merge(
        directions[["date", "arm", "direction"]], on=["date", "arm"], how="left", validate="many_to_one")
    assert checked.direction.notna().all()
    assert np.array_equal(checked.side, np.where(checked.direction > 0, 1, -1))
    long = checked.side.eq(1)
    assert checked.loc[~long, "short_ok"].all()
    desired = np.where(long, .05, .1)
    fill = np.where(long, checked.long_entry, checked.short_entry)
    expected_r = np.where(long, checked.long_r, checked.short_r)
    expected_close = np.where(long, checked.long_close, checked.short_close)
    compare(checked.desired, desired, "desired weight")
    compare(checked.filled, desired * fill, "filled weight")
    compare(checked.asset_r, np.where(fill, expected_r, np.nan), "asset return")
    np.testing.assert_array_equal(checked.exit_close_proxy, fill & expected_close)
    np.testing.assert_array_equal(checked.exit_week, checked.exit_week_tape)
    assert checked.groupby(["arm", "date"]).desired.sum().le(1 + 1e-12).all()

    calendar = frame[["date", "exit_week", "entry_at", "exit_at", "borrow_days"]].drop_duplicates().set_index("date").sort_index()
    assert calendar.index.is_unique
    for key in ("exit_week", "entry_at", "exit_at"):
        np.testing.assert_array_equal(weeks[key], calendar.loc[weeks.date, key])
    return calendar


def rebuild(phase):
    weeks = pd.read_parquet(SOURCE / f"{phase}_weeks.parquet")
    orders = pd.read_parquet(SOURCE / f"{phase}_orders.parquet")
    directions = pd.read_csv(SOURCE / f"{phase}_directions.csv", parse_dates=["date"])
    metrics = pd.read_csv(SOURCE / f"{phase}_metrics.csv").set_index(["arm", "fee"])
    calendar = verify_orders(phase, orders, directions, weeks)
    group_orders = {(arm, date): g for (arm, date), g in orders.groupby(["arm", "date"])}
    all_arms = set(directions.arm)
    assert len(all_arms) == 8 and set(weeks.arm) == all_arms and set(orders.arm) == all_arms
    assert len(calendar) == (153 if phase == "validation" else 295)
    assert len(weeks) == len(calendar) * len(all_arms) * len(FEES)
    max_error = 0.
    for (arm, fee), group in weeks.groupby(["arm", "fee"]):
        group = group.sort_values("date")
        np.testing.assert_array_equal(group.date, calendar.index)
        current = {}
        rows = []
        for d in calendar.index:
            positions = group_orders.get((arm, d))
            held, observed, desired = {}, {}, 0
            close_fallback = intended_short = 0
            if positions is not None:
                desired = len(positions)
                intended_short = int(positions.side.eq(-1).sum())
                close_fallback = int(positions.exit_close_proxy.sum())
                for row in positions.itertuples():
                    if row.filled > 0:
                        key = (row.side, row.symbol)
                        held[key] = float(row.filled)
                        observed[key] = float(row.asset_r)
            realized = {k: 0. if np.isnan(v) else v for k, v in observed.items()}
            turnover = sum(abs(held.get(k, 0.) - current.get(k, 0.)) for k in held.keys() | current.keys())
            gross = sum(k[0] * weight * realized[k] for k, weight in held.items())
            long = sum(w for k, w in held.items() if k[0] == 1)
            short = sum(w for k, w in held.items() if k[0] == -1)
            commission = turnover * fee / 10000
            borrow = short * FEES[fee] * float(calendar.loc[d, "borrow_days"]) / 365
            net = gross - commission - borrow
            rows.append(dict(net=net, gross_ret=gross, turnover=turnover, trading_cost=commission,
                             borrow_cost=borrow, long_w=long, short_w=short, net_exposure=long-short,
                             missing=sum(np.isnan(v) for v in observed.values()), close_fallback=close_fallback,
                             intended_n=desired, filled_n=len(held), intended_short_n=intended_short))
            current = {k: weight * (1 + realized[k]) / (1 + net) for k, weight in held.items()}
        rebuilt = pd.DataFrame(rows)
        expect = group[rebuilt.columns].to_numpy(dtype=float)
        compare(rebuilt, expect, f"{phase}/{arm}/{fee} weekly ledger")
        max_error = max(max_error, np.abs(rebuilt.to_numpy() - expect).max())
        elapsed = (calendar.exit_at.iloc[-1]-calendar.entry_at.iloc[0]).total_seconds()/86400
        r = rebuilt.net.to_numpy()
        equity = np.r_[1., np.cumprod(1 + r)]
        calculated = [equity[-1] ** (365.2425/elapsed)-1, 1e4*r.mean(),
                      float((1-equity/np.maximum.accumulate(equity)).max()), r.mean()/r.std(ddof=1)*np.sqrt(52)]
        compare(calculated, metrics.loc[(arm, fee), ["cagr", "mean_bps", "max_drawdown", "sharpe"]].to_numpy(),
                f"{phase}/{arm}/{fee} risk metrics")
    return weeks, orders, dict(weeks=len(weeks), trades=len(orders), max_absolute_error=float(max_error))


def window(weekly):
    w = np.r_[1., (1 + weekly.net).cumprod().to_numpy()]
    trough = int(np.argmax(1 - w / np.maximum.accumulate(w)))
    peak = int(np.argmax(w[:trough + 1]))
    return peak, trough, float(1 - w[trough]/w[peak])


def compounded_effect(base, g05):
    """Allocate the fixed-window drawdown difference across three accounting paths."""
    def value(active):
        x = {k: (g05 if k in active else base)[k] for k in COMPONENTS}
        return 100 * (1-np.prod(1+x["gross_ret"]-x["trading_cost"]-x["borrow_cost"]))
    result = {}
    for key in COMPONENTS:
        rest = [k for k in COMPONENTS if k != key]
        result[key] = sum((value((*s, key)) - value(s)) / (3 * comb(2, n))
                          for n in range(3) for s in combinations(rest, n))
    compare(sum(result.values()), value(COMPONENTS)-value(()), "compounded attribution")
    return result


def attribution(weekly, orders):
    b, a = [weekly.loc[weekly.arm.eq(arm) & weekly.fee.eq(30)].sort_values("date").reset_index(drop=True)
            for arm in ("BASE", "G05_FIXED")]
    peak, trough, base_dd = window(b)
    new_peak, new_trough, g05_dd = window(a)
    assert (peak, trough) == (new_peak, new_trough) and peak > 0
    baseline, g05 = b.iloc[peak:trough], a.iloc[peak:trough]
    delta = (g05[["net", *COMPONENTS]] - baseline[["net", *COMPONENTS]])*10000
    delta.insert(0, "date", g05.date)
    delta["base_net_bps"] = baseline.net*10000
    delta["g05_net_bps"] = g05.net*10000
    delta["base_short_w"] = baseline.short_w
    delta["g05_short_w"] = g05.short_w
    for column in ("trading_cost", "borrow_cost"):
        delta[column] *= -1  # express costs as contribution to the candidate's extra net return
    compare(delta.net, delta[list(COMPONENTS)].sum(axis=1), "additive weekly decomposition")
    worst = delta.nsmallest(4, "net")
    receipts = orders.loc[orders.arm.isin(["BASE", "G05_FIXED"]) & orders.date.isin(worst.date)].copy()
    assert receipts.side.eq(-1).all()
    receipts["gross_bps"] = receipts.side*receipts.filled*receipts.asset_r.fillna(0)*10000
    stocks = receipts.pivot(index=KEY, columns="arm", values="gross_bps").fillna(0)
    stocks["delta_gross_bps"] = stocks.G05_FIXED - stocks.BASE
    compare(stocks.delta_gross_bps.groupby(level=0).sum().reindex(worst.date), worst.gross_ret, "stock attribution")
    save(OUT / "drawdown_weeks.csv", lambda tmp: delta.to_csv(tmp, index=False))
    save(OUT / "worst_short_weeks.csv", lambda tmp: worst.to_csv(tmp, index=False))
    save(OUT / "worst_short_stocks.csv", lambda tmp: stocks.to_csv(tmp))
    return dict(peak=str(b.date.iloc[peak-1].date()), trough=str(b.date.iloc[trough-1].date()),
                base_drawdown=base_dd, g05_drawdown=g05_dd,
                drawdown_contribution_pp=compounded_effect(baseline, g05),
                arithmetic_delta_bps=delta[["net", *COMPONENTS]].sum().to_dict(),
                worst_weeks=worst.assign(date=worst.date.dt.strftime("%Y-%m-%d")).to_dict(orient="records"))


def audit():
    receipt = read(SOURCE / "complete.json")
    for name, digest in receipt["files"].items():
        assert sha(SOURCE / name) == digest, name
    _, _, val = rebuild("validation")
    weeks, orders, hist = rebuild("test")
    composition = attribution(weeks, orders)
    results = dict(validation=val, history=hist, drawdown=composition,
                   formal_receipt_sha=sha(SOURCE/"complete.json"),
                   files={p.name:sha(p) for p in OUT.glob("*.csv")})
    note(OUT / "complete.json", results)
    print(json.dumps(results, indent=2), flush=True)


def publish():
    import durable_research_worker as worker

    job_path = OUT / "job.json"
    if not job_path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        script = OUT / Path(__file__).name
        shutil.copy2(Path(__file__), script)
        reference = [ORDERS / p / "P6_MUON_SQRELU_linear/L20.parquet" for p in ("validation", "test")]
        manifest = OUT / "manifest.json"
        note(manifest, dict(python=sys.version, versions={n:importlib.metadata.version(n) for n in ("numpy","pandas","pyarrow")},
                            files={str(p):sha(p) for p in [script, SOURCE/"manifest.json", *reference]}))
        job = dict(id="fixed_short_specialists_audit_a001", attempt="fixed-short-specialists-audit-a001",
                   priority=66, resource="cpu", cwd=str(OUT), hash_manifest=str(manifest), resume_safe=True,
                   commands=[[sys.executable,"-B","-u",str(script),"audit"]],
                   env=dict(QUANT_PROJECT_ROOT=str(ROOT), OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"),
                   needs_states=["fixed_short_specialists_a001_report"], outputs=[str(OUT/n) for n in
                   ("complete.json", "drawdown_weeks.csv", "worst_short_weeks.csv", "worst_short_stocks.csv")])
        note(job_path, job)
    worker.publish_job(CENTRAL, read(job_path))
    print(job_path)


if __name__ == "__main__":
    {"audit": audit, "publish": publish}[sys.argv[1]]()
