import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_surrogate_residual_suite as suite


def test_linear_residual_removes_base_projection():
    base = np.linspace(-2, 2, 101)
    signal = 1.5 + 2 * base - .4 * np.tanh(base) + np.sin(np.arange(len(base))) * .01
    residual, _ = suite.linear_residual(base, signal, base, signal, penalty=1e-10)
    design = np.column_stack([np.ones(len(base)), base, np.tanh(base)])
    assert np.max(np.abs(design.T @ residual)) < 1e-7


def test_hierarchical_decomposition_is_exact_and_centered():
    frame = pd.DataFrame({
        "date": [1] * 5 + [2] * 5,
        "effective_group": [0, 0, 1, 1, 1] * 2,
        "u": [1., 3., 2., 6., 10., -2., 4., 1., 5., 9.],
    })
    result = suite.decompose(frame)
    np.testing.assert_allclose(result.u, result.u_market + result.u_group + result.u_stock)
    np.testing.assert_allclose(result.groupby(["date", "effective_group"]).u_stock.mean(), 0., atol=1e-12)
    weighted = result.groupby("date").u_group.mean()
    np.testing.assert_allclose(weighted, 0., atol=1e-12)


def test_theta_selection_includes_exact_baseline_fallback():
    base = np.array([-1., 1., -1., 1.])
    feature = np.zeros(4)
    y = np.array([0, 1, 0, 1])
    theta, trace = suite.select_theta(base, feature, y)
    assert theta == 0
    assert 0 in set(trace.theta)


def test_direction_labels_explicitly_binarize_continuous_gaps():
    labels = suite.direction_labels(np.array([-.02, 0., .01, .04]))
    np.testing.assert_array_equal(labels, np.array([0, 0, 1, 1], dtype=np.int8))


def test_classification_rejects_continuous_targets():
    with np.testing.assert_raises_regex(ValueError, "must be binary"):
        suite.classification(np.array([-1., 1.]), np.array([-.02, .03]))


def test_safe_lambda_falls_back_to_exact_zero_when_any_fold_fails():
    rows = [
        {"fold": 2019, "lambda": 0., "sharpe": 1., "mean_net_bps": 10.},
        {"fold": 2020, "lambda": 0., "sharpe": 1., "mean_net_bps": 10.},
        {"fold": 2019, "lambda": .125, "sharpe": 1.1, "mean_net_bps": 12.},
        {"fold": 2020, "lambda": .125, "sharpe": 1.04, "mean_net_bps": 12.},
    ]
    lock = suite.select_safe_lambda(rows)
    assert not lock["pass"]
    assert lock["lambda"] == 0


def test_safe_lambda_requires_both_folds_and_can_release():
    rows = [
        {"fold": fold, "lambda": value, "sharpe": sharpe, "mean_net_bps": mean}
        for fold, values in {
            2019: [(0., 1., 10.), (.125, 1.1, 12.)],
            2020: [(0., .9, 9.), (.125, 1., 11.)],
        }.items()
        for value, sharpe, mean in values
    ]
    lock = suite.select_safe_lambda(rows)
    assert lock["pass"]
    assert lock["lambda"] == .125


def test_shuffle_is_deterministic_and_distribution_preserving():
    values = np.arange(20)
    first = suite.shuffled(values, 42)
    second = suite.shuffled(values, 42)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(np.sort(first), values)
