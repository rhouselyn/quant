"""Apply the frozen IO and stock execution rules to quote attention forecasts."""

import numpy as np
import pandas as pd

from io_native_data import DAYS, MONEYNESS
from run_io_native import ARMS as GRU_ARMS, LABELS, hedge_selector, passive_replay
from io_weekly_fit import hedge
from run_io_weekly import COSTS, MULTIPLIER, TICK, es, replay, summarize


def pass_one(weeks, book, tape, scenario, arm, predictions):
    signals, _, error = predictions
    expanded = arm.endswith("_open")
    fee, ticks = COSTS[scenario]
    results = []
    for task, family in [("direction", ("bull", "bear")), ("volatility", ("straddle",))]:
        actions = passive_replay(weeks, signals, error, tape, scenario, family, expanded)
        results.append(replay(weeks, tape, actions).assign(task=task))
    for phase in ("validation", "historical"):
        source = book[book.mature & book.phase.eq(phase)].assign(option_cost=2 * (fee + ticks * TICK * MULTIPLIER))
        select = hedge_selector(signals, error, tape) if expanded else None
        results.append(hedge(source, tape, signals, error, mode="model", select=select).assign(task="protection"))
    return pd.concat(results).assign(scenario=scenario, policy=arm)


def evaluate(weeks, candidates, runs, out, weekly, gru, arms):
    book = pd.read_parquet(weekly / "hedge_calendar.parquet")
    prior = pd.read_parquet(gru / "weekly.parquet")
    older = pd.read_parquet(weekly / "model_weekly.parquet")
    paired_cols = ["date", "scenario", "policy", "task", "action", "net"]
    pd.testing.assert_frame_equal(prior[prior.policy.isin(LABELS)][paired_cols].reset_index(drop=True),
                                  older[older.policy.isin(LABELS)][paired_cols].reset_index(drop=True))
    common = ["date", "task", "phase", "action", "net"]
    baseline = {}
    for name in ["native_fixed", "native_grid"]:
        baseline[name] = (pd.read_parquet(gru / f"{name}_forecasts.parquet"), None,
                          pd.read_parquet(gru / f"{name}_oof.parquet"))
    baseline["IO-only"] = (
        pd.read_parquet(weekly / "forecasts.parquet").query("model=='IO-only'").set_index("row"), None,
        pd.read_parquet(weekly / "oof_residuals.parquet").query("model=='IO-only'").set_index("row"))
    result = [prior]
    for scenario in COSTS:
        tape = {(row.date, row.template): row for row in candidates[candidates.scenario.eq(scenario)].itertuples()}
        for arm in ["IO-only", *GRU_ARMS]:
            name = "native_grid" if arm.startswith("native_grid") else arm
            reproduced = pass_one(weeks, book, tape, scenario, arm, baseline[name])
            observed = prior[prior.policy.eq(arm) & prior.scenario.eq(scenario)]
            for frame in [observed, reproduced]:
                if frame[common].isna().any().any():
                    raise ValueError(f"incomplete baseline rows for {arm}")
            pd.testing.assert_frame_equal(observed[common].sort_values(common[:3]).reset_index(drop=True),
                                          reproduced[common].sort_values(common[:3]).reset_index(drop=True))
        for i, arm in enumerate(arms):
            result.append(pass_one(weeks, book, tape, scenario, arm,
                                   runs["quote_fixed" if i == 0 else "quote_grid"]))
    results = pd.concat(result, ignore_index=True)
    assert not results.duplicated(["scenario", "task", "policy", "date"]).any()
    results.to_parquet(out / "weekly.parquet", index=False)
    executions = results.loc[results.premium.gt(0)].merge(
        candidates[["date", "scenario", "template", "symbols", "signs", "signal_debit", "actual_exit"]],
        left_on=["date", "scenario", "action"], right_on=["date", "scenario", "template"], how="left",
        validate="many_to_one")
    assert executions.symbols.notna().all()
    executions.to_parquet(out / "selected_contracts.parquet", index=False)
    metrics = pd.concat([summarize(g).assign(task=task) for task, g in results.groupby("task")])
    upside = results[results.stock_net.gt(0)].groupby(["phase", "scenario", "policy", "task"]).agg(
        actual=("net", "mean"), stock=("stock_net", "mean"))
    metrics.merge((upside.actual / upside.stock).rename("upside_capture"), on=["phase", "scenario", "policy", "task"],
                  how="left").to_csv(out / "metrics.csv", index=False)
    paired(results, arms).to_csv(out / "paired.csv", index=False)
    compare_iv(weeks, runs, gru, out)
    print("Reproduced IO-only and GRU weekly actions and net returns at both cost levels", flush=True)


def compare_iv(weeks, runs, gru, out):
    table = pd.read_parquet(gru / "iv_predictions.parquet")
    keys = pd.MultiIndex.from_frame(table[["date", "days", "log_moneyness"]])
    assert keys.equals(pd.MultiIndex.from_product([weeks.date, DAYS, MONEYNESS], names=keys.names))
    for group, (_, prediction, _) in runs.items():
        table[group] = prediction.ravel()
    for field in ["phase", "mature"]:
        table[field] = table.date.map(weeks.set_index("date")[field])
    valid = table[table.mature & table.phase.ne("train") & table.observed_change.notna()]
    cols = ["persistence", "IO-only_extrapolated", "native_fixed", "native_grid", *runs]
    difference = valid[cols].sub(valid.observed_change, axis=0).abs().assign(phase=valid.phase, days=valid.days)
    by_term = difference.melt(["phase", "days"], var_name="model", value_name="abs_error")
    overall = by_term.assign(days=0)
    summary = pd.concat([by_term, overall]).groupby(["phase", "model", "days"]).abs_error.agg(
        coverage="count", mae="mean").reset_index()
    summary.to_csv(out / "iv_comparison.csv", index=False)


def paired(frame, arms):
    rng = np.random.default_rng(42)
    pairs = [(arms[0], "IO-only"), (arms[0], GRU_ARMS[0]), (arms[1], GRU_ARMS[1]),
             (arms[1], arms[0]), (arms[2], arms[1]), (arms[2], GRU_ARMS[2]), (arms[2], "IO-only")]
    records = []
    for key, group in frame[frame.mature & frame.phase.ne("train")].groupby(["phase", "scenario", "task"]):
        values = group.pivot(index="date", columns="policy", values="net")
        assert values.notna().all().all()
        n = len(values)
        start = rng.integers(n, size=(4000, int(np.ceil(n / 4)), 1))
        indices = ((start + np.arange(4)) % n).reshape(len(start), -1)[:, :n]
        for model, reference in pairs + ([(arms[2], "fixed"), (arms[2], "cash_reserve")] if key[2] == "protection" else []):
            delta = (values[model] - values[reference]).to_numpy()
            lo, hi = np.quantile(delta[indices].mean(-1), [.025, .975])
            records.append((*key, model, reference, n, delta.mean(), lo, hi,
                            es(values[model]) - es(values[reference]), int(np.count_nonzero(delta))))
    return pd.DataFrame(records, columns=["phase", "scenario", "task", "model", "reference", "weeks", "delta",
                                         "lo", "hi", "es_delta", "changed_weeks"])
