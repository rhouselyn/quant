"""Queue the cash, fixed-put and three-product put selector on a frozen stock book."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from io_weekly_fit import hedge
from quant_mvp.long_only import performance
from r1111_common import moving_block_bootstrap, sha256, write_json
from run_io_weekly import CAPITAL, COSTS, MULTIPLIER, TICK, es

BATCH = "option_put_rotation_v1"
DEPENDENCY = "stock_option_joint_v1"
PRODUCTS = ("IO", "HO", "MO")
PHASES = {"validation": 51, "historical": 41}
PARENT = Path("outputs/io_ho_mo_hedge_v1")
BOOK = Path("outputs/io_weekly_v1/stock_book.parquet")
PARENT_FILES = ("panel.parquet", "trades.parquet", "solo_pred.parquet", "solo_oof.parquet", "weekly.parquet")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def state(out, status, **details):
    record = dict(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **details)
    write_json(out / "state.json", record)
    print(record, flush=True)


def verify(files):
    for path, expected in files.items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"Frozen input or source changed: {path}")


def inputs(root):
    directory = root / PARENT
    panel, trades, forecasts, residuals, reference = (pd.read_parquet(directory / name) for name in PARENT_FILES)
    columns = ["date", "entry", "exit", "phase", "mature"]
    calendar = panel.loc["IO", columns]
    for product in ("HO", "MO"):
        pd.testing.assert_frame_equal(panel.loc[product, columns], calendar)
    assert calendar.date.is_unique and calendar.date.is_monotonic_increasing
    stock = pd.read_parquet(root / BOOK).rename(columns={"net": "stock_net"})
    rows = calendar.join(stock.set_index(["entry", "exit"], verify_integrity=True)["stock_net"], on=["entry", "exit"])
    rows["beta"] = np.nan  # The stock scenarios use realized B0 portfolio returns directly.
    bank = rows.join(residuals.protect.unstack("product").reindex(columns=PRODUCTS)).dropna(
        subset=["stock_net", *PRODUCTS])
    assert len(bank) == 61 and bank.phase.eq("train").all() and bank.mature.all()
    assert (bank.exit > bank.date).all() and bank.exit.max() < pd.Timestamp("2025-01-01")
    eligible = rows.loc[rows.mature & rows.stock_net.notna() & rows.phase.isin(PHASES)]
    assert eligible.groupby("phase").size().to_dict() == PHASES
    assert (eligible.date < eligible.entry).all() and (eligible.entry < eligible.exit).all()
    assert np.isfinite(forecasts.protect).all()
    option_pnl = (forecasts.protect * panel.last_index * MULTIPLIER).unstack("product").set_axis(
        calendar.date, axis=0)
    tapes = {}
    for fee in COSTS:
        for product in PRODUCTS:
            quotes = trades.loc[product].query("scenario == @fee")
            assert quotes.date.is_unique and quotes.date.tolist() == calendar.date.tolist()
            done = quotes[quotes.lots.eq(1)]
            assert done.status.eq("filled").all()
            np.testing.assert_array_equal(done.actual_exit, done.date.map(calendar.set_index("date").exit))
            np.testing.assert_allclose(done.pnl, done.exit_cash - done.entry_debit, atol=1e-9, rtol=0.)
            tapes[fee, product] = {row.date: row for row in quotes.itertuples(index=False)}
    return eligible, bank, option_pnl, panel.last_index.unstack("product"), tapes, reference


def choose(stock_scenarios, put_scenarios, affordable):
    cash_es = es(stock_scenarios)
    improvements = {product: cash_es - es(stock_scenarios + pnl) for product, pnl in put_scenarios.items()}
    candidates = {product: improvements[product] for product in PRODUCTS
                  if affordable[product] and improvements[product] > 0.}
    return max(candidates, key=candidates.get, default=None), improvements


def prepare(root, out):
    manifest = out / "input_manifest.json"
    if manifest.exists():
        verify(read(manifest)["files"])
        return
    parent = root / PARENT
    verification = read(parent / "verification.json")
    assert verification["state"] == "complete" and verification["held_out_weeks"] == PHASES
    verify({str(parent / name): verification["hashes"][name] for name in PARENT_FILES})
    parent_lock = read(parent / "lock.json")
    assert sha256(root / BOOK) == parent_lock[BOOK.as_posix()]
    queued, bank, *_ = inputs(root)
    stock = np.array([-.08, 0., .04])
    put = dict(IO=np.array([.02, 0., -.01]), HO=np.array([.01, 0., -.01]), MO=np.array([.04, 0., -.02]))
    assert choose(stock, put, dict(IO=True, HO=True, MO=False))[0] == "IO"
    assert choose(stock, put, dict(IO=True, HO=True, MO=True))[0] == "MO"
    assert choose(stock, {k: -v for k, v in put.items()}, dict(IO=True, HO=True, MO=True))[0] is None
    assert choose(stock, dict(IO=put["IO"], HO=put["IO"], MO=-put["MO"]),
                  dict(IO=True, HO=True, MO=True))[0] == "IO"
    source = out / "source"
    source.mkdir(exist_ok=True)
    scripts = [Path(__file__), *(root / "scripts" / name for name in
                                ("io_weekly_fit.py", "io_weekly_data.py", "r1111_common.py", "run_io_weekly.py"))]
    for script in scripts:
        shutil.copy2(script, source / script.name)
    runtime = [root / "src/quant_mvp" / name for name in ("long_only.py", "dataset_store.py")]
    hashed = [root / BOOK, root / "docs/research_20261120_option_put_rotation_protocol.md",
              parent / "verification.json", parent / "lock.json", *(parent / name for name in PARENT_FILES),
              *runtime, *source.glob("*.py")]
    write_json(manifest, dict(files={str(p): sha256(p) for p in hashed}, predecessor=DEPENDENCY,
                              scenario_weeks=len(bank), phases=queued.groupby("phase").size().to_dict(),
                              selection_check="passed"))
    state(out, "prepared", scenario_weeks=len(bank), weeks=PHASES)


def replay_all(root, out):
    weeks, bank, forecasts, levels, tapes, reference = inputs(root)
    weekbooks, decisions = [], []
    for scenario, (fee, ticks) in COSTS.items():
        roundtrip = 2 * (fee + ticks * TICK * MULTIPLIER)
        for phase in PHASES:
            rows = weeks.loc[weeks.phase.eq(phase)]
            arms = [("reserve_cash", "IO", "cash_reserve"), *((f"{p}_fixed", p, "fixed") for p in PRODUCTS)]
            for policy, product, mode in arms:
                tape = {(day, "protect"): trade for day, trade in tapes[scenario, product].items()}
                result = hedge(rows, tape, mode=mode)
                previous = reference.loc[reference.scenario.eq(scenario) & reference.phase.eq(phase)
                                         & reference.policy.eq(policy)].reset_index(drop=True)
                matched = ["date", "stock_net", "net", "nav", "option_net", "cost", "premium", "status"]
                pd.testing.assert_frame_equal(result[matched], previous[matched], check_exact=True)
                weekbooks.append(result.assign(policy=policy, scenario=scenario))

            def select(row, nav, remaining):
                history = bank.loc[bank.exit.lt(row.date)]
                assert len(history) >= 20
                limit = min(remaining, .05 * nav)
                stock_returns = .95 * history.stock_net.to_numpy()
                candidates = {p: tapes[scenario, p][row.date] for p in PRODUCTS}
                affordable = {p: 0 < trade.signal_debit <= limit for p, trade in candidates.items()}
                payoffs = {p: (forecasts.at[row.date, p] + history[p].to_numpy()
                               * levels.at[row.Index, p] * MULTIPLIER - roundtrip) / nav for p in PRODUCTS}
                assert np.isfinite(stock_returns).all() and all(np.isfinite(v).all() for v in payoffs.values())
                picked, improvements = choose(stock_returns, payoffs, affordable)
                for p in PRODUCTS:
                    decisions.append(dict(date=row.date, phase=phase, scenario=scenario, product=p,
                                          stock_es95=es(stock_returns), es95_improvement=improvements[p],
                                          scenario_weeks=len(history), latest_scenario_exit=history.exit.max(),
                                          affordable=affordable[p], selected=p == picked, nav_before=nav,
                                          signal_debit=candidates[p].signal_debit, premium_limit=limit))
                return candidates[picked]._replace(template=picked) if picked else None

            seed_tape = {(day, "protect"): trade for day, trade in tapes[scenario, "IO"].items()}
            result = hedge(rows, seed_tape, select=select)
            weekbooks.append(result.assign(policy="dynamic", scenario=scenario))

    weekly = pd.concat(weekbooks, ignore_index=True)
    choices = pd.DataFrame(decisions)
    assert len(weekly) == 920 and len(choices) == 552
    assert choices.latest_scenario_exit.lt(choices.date).all()
    assert choices.loc[choices.selected, "affordable"].all()
    assert choices.loc[choices.selected, "es95_improvement"].gt(0.).all()
    metrics, pairs = [], []
    for (phase, scenario), sample in weekly.groupby(["phase", "scenario"]):
        pivot = sample.pivot(index="date", columns="policy", values="net")
        assert len(pivot) == PHASES[phase] and pivot.notna().all().all()
        for policy, arm in sample.groupby("policy"):
            prior = np.r_[CAPITAL, arm.nav.to_numpy()[:-1]]
            np.testing.assert_allclose(arm.net, .95 * arm.stock_net + arm.option_net, rtol=0, atol=1e-12)
            np.testing.assert_allclose(arm.nav / prior - 1, arm.net, rtol=0, atol=1e-12)
            for start in range(0, len(arm), 13):
                premium = arm.premium.iloc[start:start + 13]
                assert premium.gt(0.).sum() <= 6 and premium.sum() <= .05 * prior[start] + 1e-8
            metrics.append(dict(phase=phase, scenario=scenario, policy=policy, weeks=len(arm),
                                **performance(arm.net), es95=es(arm.net), fills=int(arm.premium.gt(0).sum()),
                                premium=arm.premium.sum(), option_cost=arm.cost.sum(),
                                option_pnl=(arm.option_net * prior).sum()))
        dynamic = performance(pivot.dynamic)
        for control in ("reserve_cash", *(f"{p}_fixed" for p in PRODUCTS)):
            diff = pivot.dynamic - pivot[control]
            interval = moving_block_bootstrap(diff, blocks=(4,), reps=4000)["L4"]
            base = performance(pivot[control])
            pairs.append(dict(phase=phase, scenario=scenario, reference=control, weeks=len(diff),
                              mean_delta_bps=1e4 * diff.mean(), ci_low_bps=1e4 * interval["lo"],
                              ci_high_bps=1e4 * interval["hi"], return_delta=dynamic["total_return"] - base["total_return"],
                              drawdown_delta=dynamic["max_drawdown"] - base["max_drawdown"]))
    report = out / "report"
    report.mkdir(exist_ok=True)
    weekly.to_parquet(report / "weekly.parquet", index=False)
    choices.to_parquet(report / "choices.parquet", index=False)
    pd.DataFrame(metrics).to_csv(report / "metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(report / "paired.csv", index=False)
    write_json(report / "complete.json", dict(status="complete", weekly_rows=len(weekly),
                                             reproduced_controls=736, choices=len(choices),
                                             files={p.name: sha256(p) for p in report.iterdir()}))


def run(root, out):
    lock = out / "supervisor.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"task": BATCH, "pid": os.getpid()}, stream)
    try:
        complete = out / "report/complete.json"
        if complete.exists():
            result = read(complete)
            verify({str(complete.parent / name): digest for name, digest in result["files"].items()})
            state(out, "complete", weekly_rows=result["weekly_rows"])
            return
        parent = root / "outputs" / DEPENDENCY
        while (upstream := read(parent / "state.json"))["status"] != "complete":
            state(out, "waiting_dependencies", dependency=DEPENDENCY, parent_status=upstream["status"],
                  parent_updated_at=upstream.get("updated_at"), parent_error=upstream.get("error"))
            time.sleep(30)
        upstream_report = parent / "report/complete.json"
        upstream_result = read(upstream_report)
        assert upstream_result["status"] == "complete" and upstream_result["runs"] == 9
        verify({str(upstream_report.parent / name): digest for name, digest in upstream_result["files"].items()})
        verify(read(out / "input_manifest.json")["files"])
        write_json(out / "dependency_lock.json", dict(predecessor=DEPENDENCY, report_sha256=sha256(upstream_report)))
        state(out, "replaying")
        replay_all(root, out)
        state(out, "complete", weekly_rows=read(complete)["weekly_rows"])
    except Exception as error:
        state(out, "failed", error=repr(error))
        raise
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "outputs" / BATCH
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(root, out)
        return
    verify(read(out / "input_manifest.json")["files"])
    frozen = out / "source" / Path(__file__).name
    if Path(__file__).resolve() != frozen:
        subprocess.run([sys.executable, "-u", str(frozen), "run", "--root", str(root)], cwd=root, check=True)
        return
    run(root, out)


if __name__ == "__main__":
    main()
