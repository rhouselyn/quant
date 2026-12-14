"""Independent completion and paired weekly audit for industry-cluster MoE."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import r1111_common as common  # noqa: E402


WORKER = ROOT / "outputs/research_worker_v1"
BATCH = ROOT / "outputs/industry_cluster_moe_v1"
REPORT = BATCH / "report"
OLD_REPORT = ROOT / "outputs/grouped_ffn_single_seed_v1/report"
JOBS = (
    "industry_cluster_moe_a002_preflight_cpu",
    "industry_cluster_moe_a002_preflight_cuda",
    "industry_cluster_moe_a002_train_4",
    "industry_cluster_moe_a002_train_64",
    "industry_cluster_moe_a002_train_384",
    "industry_cluster_moe_a002_report",
)
PORTFOLIOS = {
    "PARENT": "P6_MUON_SQRELU",
    "IC2_FFN4": "IC2_FFN4_L4",
    "IC2_FFN64": "IC2_FFN64_L4",
    "IC2_FFN384": "IC2_FFN384_L4",
    "IND29_FFN4": "IND_FFN4_L4",
}
COMPARISONS = (
    ("IC2_FFN4", "PARENT", "industry aggregation plus 4-neuron route versus parent"),
    ("IC2_FFN64", "PARENT", "64-neuron industry-family route versus parent"),
    ("IC2_FFN384", "PARENT", "full-FFN industry-family MoE versus parent"),
    ("IC2_FFN4", "IND29_FFN4", "two industry families versus 29 industries at width 4"),
    ("IC2_FFN64", "IC2_FFN4", "capacity 64 versus 4 with identical routes"),
    ("IC2_FFN384", "IC2_FFN64", "capacity 384 versus 64 with identical routes"),
    ("IC2_FFN384", "IC2_FFN4", "capacity 384 versus 4 with identical routes"),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def select(frame: pd.DataFrame, phase: str, trade_bps: int, token: str) -> pd.DataFrame:
    chosen = frame.loc[
        frame.phase.eq(phase)
        & frame.book.eq("LS50")
        & frame.trade_bps.eq(trade_bps)
        & frame.borrow_annual.eq(.0835)
        & frame.missing_penalty.eq(0.)
        & frame.coverage_scope.eq("full_calendar")
        & frame.portfolio.str.contains(token),
        ["date", "net"],
    ]
    return chosen.sort_values("date").reset_index(drop=True)


def metric(frame: pd.DataFrame, phase: str, trade_bps: int, token: str) -> pd.Series:
    chosen = frame.loc[
        frame.phase.eq(phase)
        & frame.book.eq("LS50")
        & frame.trade_bps.eq(trade_bps)
        & frame.borrow_annual.eq(.0835)
        & frame.missing_penalty.eq(0.)
        & frame.coverage_scope.eq("full_calendar")
        & frame.portfolio.str.contains(token)
    ]
    if len(chosen) != 1:
        raise AssertionError((phase, trade_bps, token, len(chosen)))
    return chosen.iloc[0]


def main() -> None:
    states = {job: read_json(WORKER / "queue/state" / f"{job}.json") for job in JOBS}
    assert all(value["state"] == "done" and value["exit_codes"] == [0] for value in states.values())
    assert read_json(BATCH / "complete.json")["status"] == "complete"
    assert read_json(BATCH / "preflight_cpu.json")["pass"] is True
    assert read_json(BATCH / "preflight_cuda.json")["pass"] is True

    weekly = pd.read_parquet(REPORT / "weekly.parquet")
    metrics = pd.read_csv(REPORT / "metrics.csv")
    old_weekly = pd.read_parquet(OLD_REPORT / "weekly.parquet")
    old_metrics = pd.read_csv(OLD_REPORT / "metrics.csv")
    assert len(weekly) == 36000

    rows = []
    for phase, expected_weeks in (("validation", 153), ("test", 297)):
        for trade_bps in (10, 30):
            for candidate_name, control_name, question in COMPARISONS:
                candidate_token = PORTFOLIOS[candidate_name]
                control_token = PORTFOLIOS[control_name]
                candidate_source = weekly
                candidate_metrics = metrics
                control_source = old_weekly if control_name == "IND29_FFN4" else weekly
                control_metrics = old_metrics if control_name == "IND29_FFN4" else metrics
                candidate = select(candidate_source, phase, trade_bps, candidate_token)
                control = select(control_source, phase, trade_bps, control_token)
                joined = candidate.merge(control, on="date", suffixes=("_candidate", "_control"),
                                         validate="one_to_one")
                assert len(joined) == expected_weeks
                paired = common.paired_stats(
                    joined.net_candidate,
                    joined.net_control,
                    dates=joined.date,
                    label=f"{candidate_name}-{control_name}:{phase}:{trade_bps}bp",
                )
                candidate_metric = metric(candidate_metrics, phase, trade_bps, candidate_token)
                control_metric = metric(control_metrics, phase, trade_bps, control_token)
                rows.append({
                    "phase": phase,
                    "trade_bps": trade_bps,
                    "candidate": candidate_name,
                    "control": control_name,
                    "question": question,
                    "weeks": expected_weeks,
                    "candidate_cagr": float(candidate_metric.cagr),
                    "control_cagr": float(control_metric.cagr),
                    "cagr_delta_pp": 100 * float(candidate_metric.cagr - control_metric.cagr),
                    "candidate_sharpe": float(candidate_metric.sharpe),
                    "control_sharpe": float(control_metric.sharpe),
                    "sharpe_delta": float(candidate_metric.sharpe - control_metric.sharpe),
                    "candidate_mdd": float(candidate_metric.max_drawdown),
                    "control_mdd": float(control_metric.max_drawdown),
                    "mdd_delta_pp": 100 * float(candidate_metric.max_drawdown - control_metric.max_drawdown),
                    "candidate_turnover": float(candidate_metric.mean_turnover),
                    "control_turnover": float(control_metric.mean_turnover),
                    "turnover_delta_pp": 100 * float(candidate_metric.mean_turnover - control_metric.mean_turnover),
                    "mean_delta_bps": paired["mean_bps"],
                    "nw_t": paired["nw_t"],
                    "L8_lo_bps": 1e4 * paired["ci_L8"]["lo"],
                    "L8_hi_bps": 1e4 * paired["ci_L8"]["hi"],
                    "win_rate": paired["win_rate"],
                    "drop_max_week_bps": paired["drop_max_week_bps"],
                    "drop_worst_year": paired.get("drop_worst_year"),
                    "by_year_bps": json.dumps(paired.get("by_year_bps"), ensure_ascii=False, sort_keys=True),
                })

    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "paired_comparisons.csv", index=False)
    result = {
        "pass": True,
        "jobs": {job: states[job]["state"] for job in JOBS},
        "weekly_rows": len(weekly),
        "comparison_rows": len(table),
        "rows": rows,
    }
    (REPORT / "paired_comparisons.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

