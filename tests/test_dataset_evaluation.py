from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dataset_allocation import AllocationPool, fit_heads, target_long_share
from eval_dataset_experiments import compare_books, factor_attribution, rolling_market_beta, select_window


def test_paired_returns_keep_contiguous_holdings_across_holidays():
    dates = pd.to_datetime(["2023-09-22", "2023-10-13"])
    a = pd.DataFrame({"date": dates, "net": [.01, -.02],
                      "entry_at": ["2023-09-25", "2023-10-16"],
                      "exit_at": ["2023-10-16", "2023-10-23"]})
    b = a.assign(net=[.00, -.03])
    report, weekly = compare_books(a, b)
    assert report["n_effective_weeks"] == 2
    assert report["paired"]["mean_bps"] == pytest.approx(100)
    assert report["candidate"]["elapsed_days"] == 28
    assert report["candidate"]["cagr"] == pytest.approx((1.01 * .98) ** (365.2425 / 28) - 1)
    assert weekly.date.tolist() == dates.tolist()
    with pytest.raises(ValueError, match="decision weeks differ"):
        compare_books(a, b.iloc[:1])
    with pytest.raises(ValueError, match="exit_at differ"):
        compare_books(a, b.assign(exit_at=["2023-10-13", "2023-10-23"]))


def test_epoch_selection_uses_only_mature_weeks_and_venue_gate():
    dates = pd.date_range("2020-01-03", periods=101, freq="W-FRI")
    calendar = pd.DataFrame({"date": dates, "decision_at": dates,
                             "label_available_at": dates + pd.Timedelta(days=10),
                             "two_venue_short": False})
    cutoff = dates[90]
    actual = dates[dates + pd.Timedelta(days=10) < cutoff]
    scores = pd.MultiIndex.from_product([dates, ["A", "B"], range(1, 9)],
                                       names=["date", "symbol", "epoch"]).to_frame(index=False)
    scores["score"] = np.where(scores.symbol == "A", 1., -1.)
    # Out-of-scope data must not change validation of the in-scope score panel.
    scores.loc[scores.date.ge(cutoff), "score"] = np.inf
    calls = []

    def evaluate(fused, days, leg):
        assert days.equals(actual) and leg == "L20"
        assert fused.score.abs().max() == pytest.approx(1.)
        calls.append(leg)
        return pd.DataFrame({"date": days, "net": .001 + np.arange(len(days)) / 1e4,
                             "turnover": .1 if len(calls) == 3 else .2})

    result = select_window(scores, calendar, evaluate, start=dates[0], cutoff=cutoff,
                           leg="L20", fixed=(2, 3, 4))
    assert len(calls) == 6 and result["epochs"] == [3, 4, 5]
    result = select_window(scores, calendar, evaluate, start=dates[0], cutoff=cutoff,
                           leg="S10", fixed=(4, 5, 6))
    assert len(calls) == 6 and result["epochs"] == [4, 5, 6]
    assert result["eligible_weeks"] == 0


def test_factor_ols_uses_complete_pairs_and_beta_excludes_unreleased_returns():
    dates = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
    market = np.sin(np.arange(len(dates))) * .02
    schedule = pd.DataFrame({"date": dates, "decision_at": dates + pd.Timedelta(hours=18),
                             "entry_at": dates + pd.Timedelta(days=3), "exit_at": dates + pd.Timedelta(days=10)})
    weekly = schedule.assign(candidate=.0004 + 2 * market, control=market,
                             return_available_at=schedule.exit_at + pd.Timedelta(hours=18))
    weekly["diff"] = weekly.candidate - weekly.control
    factors = schedule.assign(market=market, cash=0., available_at=weekly.return_available_at)
    estimate = factor_attribution(weekly, factors, ["market"])
    assert estimate["fits"]["candidate"]["betas"]["market"] == pytest.approx(2)
    assert estimate["fits"]["candidate"]["alpha_weekly_bps"] == pytest.approx(4)
    assert factor_attribution(weekly, factors.iloc[:-1], ["market"])["status"] == "NA"
    a = rolling_market_beta(weekly, factors)
    assert a.candidate_market_beta.iloc[-1] == pytest.approx(2)
    assert a.candidate_fit_weeks.iloc[-1] == 58
    # A previous decision's latest position was still held at today's decision.
    weekly.loc[58:, "candidate"] *= -100
    factors.loc[58:, "market"] *= 100
    b = rolling_market_beta(weekly, factors)
    pd.testing.assert_frame_equal(a, b)


def test_pool_padding_and_absent_signal():
    torch.manual_seed(2)
    model = AllocationPool().eval()
    x = torch.randn(2, 30, 129)
    mask = torch.zeros(2, 30, dtype=torch.bool)
    mask[:, [0, 1, 20, 29]] = True
    expected = model(x, mask)
    x[~mask] = float("nan")
    assert torch.equal(model(x, mask), expected)
    mask[:, 20:] = False
    with pytest.raises(ValueError, match="empty leg"):
        model(x, mask)
    assert target_long_share(np.array([.2, -.2, 0., np.nan])).tolist() == [.55, .45, .50, .50]


def test_head_checkpoint_and_scores_are_invariant_to_outer_labels():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dates = pd.date_range("2020-01-03", "2024-03-01", freq="W-FRI")
        rng = np.random.default_rng(42)
        x = rng.normal(size=(len(dates), 30, 129)).astype(np.float32)
        mask = np.zeros(x.shape[:2], dtype=bool)
        mask[:, [0, 20]] = True
        can_score = np.ones(len(dates), dtype=bool)
        can_score[-1] = False
        calendar = pd.DataFrame({"date": dates, "decision_at": dates})
        labels = pd.DataFrame({"date": dates, "gap": rng.choice([-1., 1.], len(dates)),
                               "label_valid": True, "label_available_at": dates + pd.Timedelta(days=10)})
        a = fit_heads(x, mask, calendar, can_score, labels, seeds=(42,))
        labels.loc[labels.date.dt.year.ge(2024), "gap"] *= -100
        b = fit_heads(x, mask, calendar, can_score, labels, seeds=(42,))
        assert a[0]["passed"] and a[3] == b[3]
        pd.testing.assert_frame_equal(a[1], b[1])
        assert a[1].iloc[-1].target_long == .5
        history = a[4].pivot(index="step", columns="arm", values="selection_bce")
        assert np.array_equal(history.joint.iloc[:10], history.freeze10.iloc[:10])
    finally:
        torch.set_num_threads(threads)
