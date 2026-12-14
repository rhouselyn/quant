"""Independent acceptance and candidate-vs-parent audit for grouped FFN."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import r1111_common as common  # noqa: E402


WORKER = ROOT / "outputs" / "research_worker_v1"
REPORT = ROOT / "outputs" / "grouped_ffn_ap_single_seed_v1" / "report"
PARENT_REPORT = ROOT / "outputs" / "grouped_ffn_single_seed_v1" / "report"
PARENT = "P6_MUON_SQRELU"
CANDIDATES = ("IND_FFN4_L4", "GMMBIC_FFN4_L4", "APGATE_FFN4_L4")
JOBS = (
    "grouped_ffn_a002_industry",
    "grouped_ffn_a002_gmm",
    "grouped_ffn_a002_report",
    "grouped_ffn_ap_a002_train",
    "grouped_ffn_ap_a002_report",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def main() -> None:
    states = {job: read_json(WORKER / "queue" / "state" / f"{job}.json") for job in JOBS}
    assert all(value["state"] == "done" and value["exit_codes"] == [0] for value in states.values())
    parent_complete = read_json(ROOT / "outputs" / "grouped_ffn_single_seed_v1" / "complete.json")
    ap_complete = read_json(ROOT / "outputs" / "grouped_ffn_ap_single_seed_v1" / "complete.json")
    assert parent_complete["status"] == ap_complete["status"] == "complete"

    weekly = pd.read_parquet(REPORT / "weekly.parquet")
    metrics = pd.read_csv(REPORT / "metrics.csv")
    automatic_pairs = pd.read_csv(REPORT / "paired.csv")
    assert set(automatic_pairs.control) == set(automatic_pairs.portfolio)

    rows = []
    for phase, expected_weeks in (("validation", 153), ("test", 297)):
        for trade_bps in (10, 30):
            selected = weekly.loc[
                weekly.phase.eq(phase)
                & weekly.book.eq("LS50")
                & weekly.trade_bps.eq(trade_bps)
                & weekly.borrow_annual.eq(.0835)
                & weekly.missing_penalty.eq(0.)
                & weekly.coverage_scope.eq("full_calendar")
            ]
            parent = selected.loc[selected.portfolio.str.contains(PARENT), ["date", "net"]]
            assert len(parent) == expected_weeks and parent.date.is_unique
            parent_metric = metrics.loc[
                metrics.phase.eq(phase)
                & metrics.arm.eq(PARENT)
                & metrics.book.eq("LS50")
                & metrics.trade_bps.eq(trade_bps)
                & metrics.borrow_annual.eq(.0835)
                & metrics.missing_penalty.eq(0.)
                & metrics.coverage_scope.eq("full_calendar")
            ].iloc[0]
            for candidate in CANDIDATES:
                cand = selected.loc[selected.portfolio.str.contains(candidate), ["date", "net"]]
                joined = cand.merge(parent, on="date", suffixes=("_candidate", "_parent"), validate="one_to_one")
                assert len(joined) == expected_weeks
                paired = common.paired_stats(
                    joined.net_candidate,
                    joined.net_parent,
                    dates=joined.date,
                    label=f"{candidate}-{PARENT}:{phase}:{trade_bps}bp",
                )
                candidate_metric = metrics.loc[
                    metrics.phase.eq(phase)
                    & metrics.arm.eq(candidate)
                    & metrics.book.eq("LS50")
                    & metrics.trade_bps.eq(trade_bps)
                    & metrics.borrow_annual.eq(.0835)
                    & metrics.missing_penalty.eq(0.)
                    & metrics.coverage_scope.eq("full_calendar")
                ].iloc[0]
                rows.append({
                    "phase": phase,
                    "candidate": candidate,
                    "trade_bps": trade_bps,
                    "weeks": expected_weeks,
                    "candidate_cagr": float(candidate_metric.cagr),
                    "parent_cagr": float(parent_metric.cagr),
                    "cagr_delta_pp": 100 * float(candidate_metric.cagr - parent_metric.cagr),
                    "candidate_sharpe": float(candidate_metric.sharpe),
                    "parent_sharpe": float(parent_metric.sharpe),
                    "sharpe_delta": float(candidate_metric.sharpe - parent_metric.sharpe),
                    "candidate_mdd": float(candidate_metric.max_drawdown),
                    "parent_mdd": float(parent_metric.max_drawdown),
                    "mdd_delta_pp": 100 * float(candidate_metric.max_drawdown - parent_metric.max_drawdown),
                    "candidate_turnover": float(candidate_metric.mean_turnover),
                    "parent_turnover": float(parent_metric.mean_turnover),
                    "turnover_delta_pp": 100 * float(candidate_metric.mean_turnover - parent_metric.mean_turnover),
                    "mean_delta_bps": paired["mean_bps"],
                    "nw_t": paired["nw_t"],
                    "L8_lo_bps": 1e4 * paired["ci_L8"]["lo"],
                    "L8_hi_bps": 1e4 * paired["ci_L8"]["hi"],
                    "win_rate": paired["win_rate"],
                    "drop_max_week_bps": paired["drop_max_week_bps"],
                    "drop_worst_year": paired.get("drop_worst_year"),
                    "by_year_bps": paired.get("by_year_bps"),
                })

    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "candidate_vs_parent.csv", index=False)
    locks = {}
    for candidate, path in {
        "IND_FFN4_L4": ROOT / "outputs/grouped_ffn_single_seed_v1/selections/IND_FFN4_L4/lock.json",
        "GMMBIC_FFN4_L4": ROOT / "outputs/grouped_ffn_single_seed_v1/selections/GMMBIC_FFN4_L4/lock.json",
        "APGATE_FFN4_L4": ROOT / "outputs/grouped_ffn_ap_single_seed_v1/selections/APGATE_FFN4_L4/lock.json",
    }.items():
        lock = read_json(path)
        locks[candidate] = {
            "best_long_epoch": lock["best_long_epoch"],
            "best_short_epoch": lock["best_short_epoch"],
            "long_epochs": lock["long_epochs"],
            "short_epochs": lock["short_epochs"],
        }
    result = {
        "pass": True,
        "jobs": {job: states[job]["state"] for job in JOBS},
        "complete_markers": [str(PARENT_REPORT.parent / "complete.json"), str(REPORT.parent / "complete.json")],
        "automatic_paired_table_limitation": "paired.csv contains only LS50 versus same-model LONG_CASH",
        "selection_locks": locks,
        "rows": rows,
    }
    (REPORT / "candidate_vs_parent.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf8"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
