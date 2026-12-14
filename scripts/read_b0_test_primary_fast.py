"""Read-only primary-cost test replay while the full stress report finishes."""
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = ROOT / "outputs/b0_dyt_cs_adapter_test_v1/attempts/a001"
SOURCE = ATTEMPT / "source"
sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE / "src")]

import evaluate_dataset_three_year as ev  # noqa: E402
from eval_dataset_experiments import metrics  # noqa: E402


def main():
    validation_dir = ROOT / "outputs/dataset_v2/standard_v1/snapshots/validation"
    history_dir = ROOT / "outputs/dataset_v2/standard_v1/snapshots/history"
    tape = ROOT / "outputs/dataset_v2/replay_inputs/raw_open.parquet"
    eligibility = ROOT / "outputs/dataset_v2/replay_inputs_full/eligibility.parquet"
    validation, history = ev.snapshot(validation_dir), ev.snapshot(history_dir)
    validation_proxy = ev.phase_proxy(validation_dir, validation, tape, eligibility, phase="validation")
    specs = [(Path(item["run"]), Path(item["validation_scores"]), Path(item["lock"]),
              Path(item["test_scores"]), item)
             for item in json.loads((ATTEMPT / "catalog.json").read_text(encoding="utf-8"))["members"]]
    members, _ = ev.score_members(specs, validation, history, tape, validation_proxy[2])
    portfolios = ev.matched_portfolios(members)
    proxy, schedule, _ = ev.phase_proxy(history_dir, history, tape, eligibility, phase="test")
    rows = []
    for name, (data, info) in portfolios.items():
        source = ev.score_pair(proxy, data["test"]["long"], data["test"]["short"], schedule)
        for book_name, spec in ev.SCOPES.items():
            book, _ = ev.run_book(source, schedule, spec, *ev.COSTS[0])
            rows.append({"portfolio": name, "arm": info["arm"], "seed": info["seed"],
                         "ensemble": info["ensemble"], "book": book_name,
                         "weeks": len(book), **metrics(book)})
    table = pd.DataFrame(rows)
    table.to_csv(ATTEMPT / "report/quick_primary_metrics.csv", index=False)
    table["member"] = table.seed.map(lambda value: str(int(value)) if pd.notna(value) else "ensemble")
    pairs = []
    for pair, candidate, control in (("DYT_SELF-SELF", "B0_DYT_SELF", "B0_SELF"),
                                     ("G1-G0", "B0_ENTMAX_G1", "B0_ENTMAX_G0")):
        left = table[table.arm == candidate]
        right = table[table.arm == control]
        joined = left.merge(right, on=["member", "ensemble", "book"],
                            suffixes=("_candidate", "_control"), validate="one_to_one")
        for row in joined.itertuples():
            pairs.append({"pair": pair, "book": row.book, "member": row.member,
                          "ensemble": row.ensemble,
                          "candidate_mean_bps": row.mean_bps_candidate,
                          "control_mean_bps": row.mean_bps_control,
                          "delta_mean_bps": row.mean_bps_candidate - row.mean_bps_control,
                          "candidate_sharpe": row.sharpe_candidate,
                          "control_sharpe": row.sharpe_control,
                          "delta_sharpe": row.sharpe_candidate - row.sharpe_control,
                          "candidate_cagr": row.cagr_candidate,
                          "control_cagr": row.cagr_control,
                          "delta_cagr_pp": 100 * (row.cagr_candidate - row.cagr_control),
                          "weeks": row.weeks_candidate})
    paired = pd.DataFrame(pairs)
    paired.to_csv(ATTEMPT / "report/quick_primary_pairs.csv", index=False)
    print(paired.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
