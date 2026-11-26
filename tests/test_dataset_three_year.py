from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_dataset_three_year import (
    SCOPES, compare_portfolios, run_arm, run_book, select_epoch, valid_scores, window_for3,
)


def test_best_single_then_centered_window():
    values = {1: {"sharpe": .5}, 2: {"sharpe": .5}, 3: {"sharpe": .4}}
    assert window_for3(select_epoch(values), 8) == [1, 2, 3]
    assert window_for3(6, 8) == [5, 6, 7]
    assert window_for3(8, 8) == [6, 7, 8]


def test_test_scoring_rejects_any_unlocked_epoch(tmp_path):
    path = tmp_path / "scores.parquet"
    start, end = pd.Timestamp("2021-01-08"), pd.Timestamp("2022-01-01")
    frame = pd.DataFrame({"date": start, "symbol": "X", "epoch": [2, 3, 4], "score": [1., 2., 3.]})
    frame.to_parquet(path)
    assert len(valid_scores(path, start, end, [2, 3, 4])) == 3
    frame.assign(epoch=[1, 2, 3]).to_parquet(path)
    with pytest.raises(ValueError, match="checkpoint coverage"):
        valid_scores(path, start, end, [2, 3, 4])


def test_short_replay_uses_no_list_as_cash_and_open_marks_only():
    dates = pd.date_range("2018-01-05", periods=2, freq="W-FRI")
    frame = pd.MultiIndex.from_product([dates, list("ABCDE")], names=["date", "symbol"]).to_frame(index=False)
    frame["score_long"] = frame["score_short"] = np.tile(np.arange(5), 2)
    frame["amount"] = np.tile(np.arange(1, 6), 2)
    frame["short_ok"] = frame.date.eq(dates[1])
    frame["long_entry"] = frame["short_entry"] = True
    frame["long_close"] = frame["short_close"] = True
    frame["long_r"] = frame["short_r"] = -.1
    frame["exit_week"] = frame.date + pd.Timedelta(days=14)
    frame["borrow_days"] = 7
    schedule = pd.DataFrame({"date": dates, "entry_at": dates + pd.Timedelta(days=3),
                             "exit_at": dates + pd.Timedelta(days=10), "short_venue_count": [0, 1]})
    week, _ = run_book(frame, schedule, SCOPES["S10"], 10, .0835)
    assert week.net.iloc[0] == 0.
    assert week.exit_blocked_or_absent.iloc[1] == 2
    assert week.net.iloc[1] == pytest.approx(.02 - .2 * (.001 + .0835 * 7 / 365))


def test_control_comparisons_match_seed_and_budget():
    portfolios = {}
    for name, arm, seed, budget in (
        ("B0", "B0", 42, 8), ("CS", "CS", 42, 8), ("CB", "CB", 42, 8),
        ("CB_SELF", "CB_SELF", 42, 8), ("B0_12", "B0", 42, 12),
        ("CB_43", "CB", 43, 8), ("B0_43", "B0", 43, 8),
    ):
        portfolios[name] = (None, {"arm": arm, "seed": seed, "budget": budget, "ensemble": False})
    pairs = compare_portfolios(portfolios)
    assert ("CB", "CB_SELF") in pairs and ("CB", "CS") in pairs and ("CB", "B0") in pairs
    assert ("CB", "B0_12") not in pairs and ("CB", "B0_43") not in pairs
    assert run_arm("budget12_CB_SELF_F0_s42_a1") == "CB_SELF"
