from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_payoff_argmax as run


def test_low_confidence_actions_ties_and_incumbent_cash():
    assert all(run.selfcheck().values())


@pytest.mark.parametrize("prob", [[.4, .3, .2], [np.nan, .4, .6], [-.1, .5, .6], [.2, .8], [.2, .3, 1.5]])
def test_invalid_probabilities_rejected(prob):
    with pytest.raises(AssertionError): run.action(prob, 1)


def test_argmax_diagnostics_count_actions_instead_of_old_threshold(monkeypatch):
    days = pd.date_range("2020-01-03", periods=4, freq="7D")
    p = pd.DataFrame([[.40, .35, .25], [.30, .40, .30], [.30, .30, .40], [.40, .35, .25]], index=days)
    y = pd.DataFrame(dict(valid=[True, True, True, False], state=[0, 2, 2, 0]), index=days)
    monkeypatch.setattr(run, "ORIGINAL_METRICS", lambda p, y: ({"model": {"log_loss": 1.}, "loss": {}, "gain": {}}, []))
    result, _ = run.probability_metrics(p, y)
    assert result["predicted_counts"] == [1, 1, 1]
    assert result["loss"]["triggered"] == 1 and result["loss"]["precision"] == 1
    assert result["gain"]["triggered"] == 1 and result["gain"]["precision"] == 0
    assert result["confusion_true_by_pred"] == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
