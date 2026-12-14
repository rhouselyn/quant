from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QUANT_PROJECT_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/rank_risk_v1/a005/source"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_payoff_gate as gate
import payoff_gate_labels as labels


def test_actions_netting_cash_cost_and_head_recovery():
    assert all(gate.selfcheck().values())


def test_prefix_maturity_and_exact_recovery(tmp_path):
    rng = np.random.default_rng(7)
    records = [dict(date=d, symbol=f"s{i:02}", score_long=float(i), score_short=float(i),
        amount=float(51-i), short_ok=True, short_r=float(i) / 1000 + float(rng.normal(0, .01)),
        decision_at=d.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15),
        label_available_at=d.tz_localize("Asia/Shanghai") + pd.Timedelta(days=10),
        **{k: float(rng.normal()) for k in labels.FEATURES})
        for d in pd.date_range("2010-01-01", periods=45, freq="7D") for i in range(50)]
    frame = pd.DataFrame(records)
    cutoff = pd.Timestamp("2011-01-01", tz="Asia/Shanghai")
    future = [dict(r, date=pd.Timestamp("2011-02-04"), label_available_at=pd.Timestamp("2011-02-15", tz="Asia/Shanghai")) for r in records[:50]]
    rows = labels.pair_rows(pd.DataFrame(records + future), cutoff)
    assert len(rows) == 45 and max(r["last_known"] for r in rows) < cutoff
    _, _, _, a = labels.fit_prefix(frame, cutoff, 42, tmp_path / "a.pt", gate.save, epochs=3)
    labels.fit_prefix(frame, cutoff, 42, tmp_path / "b.pt", gate.save, epochs=1)
    _, _, _, b = labels.fit_prefix(frame, cutoff, 42, tmp_path / "b.pt", gate.save, epochs=3)
    for k, v in a["model"].items(): torch.testing.assert_close(v, b["model"][k], rtol=0, atol=0)
    for k in a["optimizer"]["state"]:
        for key, v in a["optimizer"]["state"][k].items():
            torch.testing.assert_close(v, b["optimizer"]["state"][k][key], rtol=0, atol=0)
    torch.testing.assert_close(a["rng"], b["rng"], rtol=0, atol=0)


def test_rank_ensemble_requires_common_pool_and_tie_by_symbol():
    with pytest.raises(AssertionError):
        labels.rank_mean([["b", "a"], ["a", "b"], ["b", "a"], ["a", "b"], ["c", "a", "b"]])
    assert labels.rank_mean([["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"],
                             ["a", "b", "c"], ["c", "b", "a"]]) == ["a", "b", "c"]


def test_export_calendar_accepts_pandas_objects_but_rejects_wrong_days():
    days = pd.date_range("2010-01-01", periods=4, freq="7D")
    chunk = pd.DataFrame(dict(date=pd.Series(list(days), dtype=object), symbol="a", encoder_score=1.))
    labels.check_chunk(chunk, days)
    with pytest.raises(AssertionError):
        labels.check_chunk(chunk, days + pd.Timedelta(days=1))
    chunk.loc[0, "encoder_score"] = np.nan
    with pytest.raises(AssertionError):
        labels.check_chunk(chunk, days)
