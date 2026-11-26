from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_dataset_exploration import (
    ARMS, MEASURES, compare_fixed, mature_labels, requested_pairs, score_panel,
    verify_context_configs, weekly_rank,
)


def test_tail_selection_precedes_label_availability():
    day = pd.Timestamp("2019-12-13")
    names = [f"{i:02d}" for i in range(40)]
    scores = pd.DataFrame({"date": day, "symbol": names, "score": np.arange(40)})
    # The highest-ranked security has no outcome. Its slot cannot be replaced.
    labels = scores.iloc[:-1].rename(columns={"score": "asset_return"})
    labels["asset_return"] /= 1000
    row = weekly_rank(scores, labels, [day]).iloc[0]
    assert row.long_top20_known == 19
    assert np.isnan(row.long_top20)
    assert row.short_bottom10 == pytest.approx(-.0045)
    assert row.rank_ic == pytest.approx(1)


def test_report_rejects_outer_scores_and_excludes_labels_at_cutoff():
    dates = pd.to_datetime(["2019-12-13", "2019-12-20"])
    sessions = pd.DataFrame({"date": dates, "decision_at": dates})
    labels = pd.DataFrame({"date": dates, "symbol": "X", "valid": True, "ret": .02,
                           "exit_at": pd.to_datetime(["2019-12-23", "2019-12-30"]),
                           "label_available_at": pd.to_datetime(["2019-12-23", "2020-01-01"])})
    _, days = mature_labels(labels, sessions)
    assert days.equals(pd.DatetimeIndex(dates[:1]))
    rows = pd.DataFrame({"date": dates[0], "symbol": "X", "score": 1., "epoch": range(1, 9)})
    assert len(score_panel(rows, days)) == 8
    rows.loc[7, "date"] = pd.Timestamp("2020-01-03")
    with pytest.raises(ValueError, match="outside"):
        score_panel(rows, days)


def test_context_comparisons_keep_each_named_control():
    arms = ("B0", "CS", "CB", "CB_SELF", "ADN", "ADN_SELF")
    pairs = requested_pairs(arms)
    assert requested_pairs(ARMS) == [("CS", "B0"), ("D2", "B0"), ("A1", "B0")]
    assert pairs == [(a, "B0") for a in arms[1:]] + [
        ("CB", "CB_SELF"), ("ADN", "ADN_SELF"), ("CB", "CS"), ("ADN", "CS")]
    weekly = pd.DataFrame(
        [{"arm": arm, "date": day, "window": "4–6", **{metric: i / 100 for metric in MEASURES}}
         for i, arm in enumerate(arms) for day in pd.date_range("2018-02-02", periods=3, freq="W-FRI")])
    rows = compare_fixed(weekly, pairs).set_index(["arm", "control", "metric"])
    assert len(rows) == 45
    assert rows.loc[("CB", "CB_SELF", "rank_ic"), "mean_delta"] == pytest.approx(-.01)
    assert rows.loc[("CB", "B0", "rank_ic"), "mean_delta"] == pytest.approx(.02)


def test_context_controls_require_matched_configs():
    cross = {"conditional_score": "bilinear", "conditional_context": "cross",
             "conditional_rank": 8, "source_sha256": "code", "learning_rate": .001}
    self_only = dict(cross, conditional_context="self")
    verify_context_configs({"CB": cross, "CB_SELF": self_only})
    with pytest.raises(ValueError, match="outside conditional_context"):
        verify_context_configs({"CB": cross, "CB_SELF": dict(self_only, learning_rate=.002)})
    with pytest.raises(ValueError, match="unexpected architecture"):
        verify_context_configs({"ADN": cross})
