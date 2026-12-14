"""Synthetic native-score provenance/causality checks; no original data builds."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("allocflow_native_data_test", SCRIPTS / "allocflow_data.py")
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


@pytest.fixture
def native_root(tmp_path, monkeypatch):
    original_spec = data._native_spec
    def short_fixture_spec(root, side, phase, out=None):
        spec = original_spec(root, side, phase, out)
        spec["run"] = Path(root) / side
        spec["snapshot"] = Path(root) / (phase + "_snapshot.json")
        if not (side == "S" and phase == "test" and out is not None):
            spec["cache"] = Path(root) / (side + "_" + phase + ".parquet")
            spec["receipt"] = spec["cache"].with_suffix(".json")
        return spec
    # Sandbox temporary roots can already exceed 180 Windows path characters.
    monkeypatch.setattr(data, "_native_spec", short_fixture_spec)
    for phase in ("validation", "test"):
        spec = data._native_spec(tmp_path, "L", phase)
        dump(spec["snapshot"], dict(snapshot_id=phase, end_exclusive="2021-01-08" if phase == "validation" else "2026-11-03"))
    for side in ("L", "S"):
        spec = data._native_spec(tmp_path, side, "validation")
        run = spec["run"]
        run.mkdir(parents=True)
        cfg = dict(seed=42, epochs=8, n_stocks=580, fit_cutoff="2018-01-01T00:00:00+08:00")
        cfg.update(dict(model_type="hierarchical_market", rankic_weight=.5) if side == "L" else dict(
            model_type="financial_return_v1", optimizer="muon", temporal_ffn_activation="squared_relu", within_group_pair_weight=.1))
        (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
        dump(run / "preprocessing.json", {"fitted_before": "2018"})
        (run / "epoch_8.pt").write_bytes(b"synthetic fixed model " + side.encode())
        monkeypatch.setitem(data.NATIVE_CHECKPOINTS, side, data._sha(run / "epoch_8.pt"))
        for phase in ("validation", "test"):
            spec = data._native_spec(tmp_path, side, phase)
            spec["cache"].parent.mkdir(parents=True, exist_ok=True)
            epochs = [2, 3, 4] if side == "S" and phase == "test" else [1, 8]
            dates = ["2018-01-05", "2018-01-12", "2021-01-01"] if phase == "validation" else ["2021-01-08"]
            rows = [dict(date=day, symbol=symbol, epoch=epoch, score=score if epoch == 8 else -100.,
                         mu_log=score if epoch == 8 else -100., available=symbol != "D",
                         long_r=np.nan, short_r=np.nan, filled=False, label_available_at="2099-01-01")
                    for day in dates for epoch in epochs for symbol, score in zip("ABCD", [0., 2., 4., 6.])]
            pd.DataFrame(rows).to_parquet(spec["cache"], index=False)
            dump(spec["receipt"], dict(stage=phase, snapshot_id=phase, epochs=epochs,
                 checkpoint_sha256={str(e): data.NATIVE_CHECKPOINTS[side] for e in epochs},
                 config_sha256=data._sha(run / "config.yaml"), preprocessing_sha256=data._sha(run / "preprocessing.json"),
                 scores_sha256=data._sha(spec["cache"]), score_semantics="conditional_mean_log_return"))
    return tmp_path


def test_fixed_e8_direction_full_pool_normalization_and_no_outcome_reads(native_root, monkeypatch):
    original = pd.read_parquet
    def score_only(*args, **kwargs):
        assert set(kwargs["columns"]) <= {"date", "symbol", "epoch", "score", "mu_log", "available"}
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", score_only)
    dates = pd.DatetimeIndex(["2018-01-05", "2018-01-12"])
    symbols = np.array(list("ABC"))
    long = data._native_score_matrix(native_root, "L", "validation", dates, symbols, {})
    short = data._native_score_matrix(native_root, "S", "validation", dates, symbols, {})
    np.testing.assert_array_equal(long, np.tile([0., 2., 4.], (2, 1)))
    np.testing.assert_allclose(short, np.tile([-2., 0., 2.], (2, 1)) / (np.std([0., 2., 4.]) + 1e-12))
    roster = np.array([[0, 1, 2], [0, 1, 2]])
    q_long, q_short = data._teacher(roster, long), data._teacher(roster, -short)
    assert (q_long[:, 2] > q_long[:, 0]).all()
    assert (q_short[:, 0] > q_short[:, 2]).all()
    # Standardization includes visible pool members outside the selected roster.
    subset = data._native_score_matrix(native_root, "S", "validation", dates, np.array(["A", "B"]), {})
    np.testing.assert_array_equal(subset, short[:, :2])


def test_missing_native_values_preserved_and_only_required_side_gates(native_root):
    dates = pd.DatetimeIndex(["2018-01-05", "2018-01-19"])
    result = data._native_score_matrix(native_root, "S", "validation", dates, np.array(["A", "D", "missing"]), {})
    assert np.isfinite(result[0, 0]) and np.isnan(result[0, 1:]).all() and np.isnan(result[1]).all()
    panel = dict(roster_L=np.arange(50)[None], roster_S=np.arange(50)[None],
                 policy_score_L=np.ones((1, 50)), policy_score_S=np.full((1, 50), np.nan))
    panel["policy_score_L"][0, :2] = np.nan
    flow = {}
    assert data._native_flow(panel, flow, ("L",)) == []
    assert flow["L_native_score_missing_rate"] == .04
    assert flow["S_native_score_missing_rate"] == 1. and not flow["S_native_score_required"]
    panel["policy_score_L"][0, 2] = np.nan
    assert data._native_flow(panel, {}, ("L",)) == ["L"]


def test_receipt_hash_epoch_family_and_split_fail_closed(native_root):
    spec = data._native_spec(native_root, "L", "validation")
    meta = json.loads(spec["receipt"].read_text())
    for key, value, message in (("scores_sha256", "wrong", "SHA"), ("stage", "test", "split"),
                                ("checkpoint_sha256", {"8": "wrong"}, "checkpoint")):
        dump(spec["receipt"], {**meta, key: value})
        with pytest.raises(ValueError, match=message):
            data._native_score_matrix(native_root, "L", "validation", pd.DatetimeIndex(["2018-01-05"]), ["A"], {})
    dump(spec["receipt"], meta)
    cfg_path = spec["run"] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg_path.write_text(yaml.safe_dump({**cfg, "seed": 43}), encoding="utf8")
    with pytest.raises(ValueError, match="seed"):
        data.native_model_spec(native_root, "L")


def test_identity_proof_reports_missing_historical_e8_without_fusion_fallback(native_root):
    proof = data.native_identity_gate(native_root)
    assert proof["validation_passed"] and not proof["history_ready"] and not proof["passed"]
    assert len(proof["pending_restores"]) == 1 and proof["pending_restores"][0]["side"] == "S"
    assert "fixed epoch8 missing" in proof["pending_restores"][0]["reason"]
    inputs = data.native_score_inputs(native_root)
    assert all(path.exists() for path in inputs)
    assert not any("native_short_test_e8" in str(path) for path in inputs)
    model = data.native_model_spec(native_root, "S")
    assert model["family"] == "P6_MUON_SQRELU" and model["checkpoint"].name == "epoch_8.pt"


def test_private_history_requires_original_model_snapshot_and_validation_bridge(native_root, tmp_path):
    out = tmp_path / "attempt"
    spec = data._native_spec(native_root, "S", "test", out)
    spec["cache"].parent.mkdir()
    pd.DataFrame(dict(date=["2021-01-08"] * 3, symbol=list("ABC"), epoch=[8]*3,
                      mu_log=[-.1, 0., .1], available=[True]*3)).to_parquet(spec["cache"], index=False)
    model = data.native_model_spec(native_root, "S")
    receipt = dict(kind="allocflow_native_short_e8_v1", stage="history", family=model["family"], seed=42,
                   epochs=[8], run=str(model["run"]), scores_sha256=data._sha(spec["cache"]),
                   config_sha256=model["config_sha256"], preprocessing_sha256=model["preprocessing_sha256"],
                   checkpoint_sha256=model["checkpoint_sha256"], snapshot_sha256=data._sha(spec["snapshot"]),
                   validation_bridge=dict(passed=True, max_abs_error=1e-8))
    dump(spec["receipt"], receipt)
    actual = data._native_score_matrix(native_root, "S", "test", pd.DatetimeIndex(["2021-01-08"]), np.array(list("ABC")), {}, out)
    assert np.isfinite(actual).all() and actual[0, 0] < actual[0, 2]
    dump(spec["receipt"], {**receipt, "validation_bridge": dict(passed=True, max_abs_error=2e-6)})
    with pytest.raises(ValueError, match="validation bridge"):
        data._native_score_matrix(native_root, "S", "test", pd.DatetimeIndex(["2021-01-08"]), ["A"], {}, out)
    spec["receipt"].unlink()
    with pytest.raises(FileNotFoundError):
        data._native_score_matrix(native_root, "S", "test", pd.DatetimeIndex(["2021-01-08"]), ["A"], {}, out)


def test_synthetic_training_panel_only_injects_requested_scores_and_keeps_old_fields(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2017-01-06", "2017-01-13"])
    symbols = np.array(list("ABC"))
    available = np.ones((2, 3), bool)
    old = dict(dates=dates.to_numpy(), symbols=symbols, h=np.ones((2, 3, 128), np.float32),
               available=available.copy(), score=np.full((2, 3), -99., np.float32))
    rosters = {"L": np.array([[0, 1, -1], [0, 1, -1]]), "S": np.array([[1, 2, -1], [1, 2, -1]])}
    scores = {"L": np.tile([4., 3., 2.], (2, 1)), "S": np.tile([3., 2., 1.], (2, 1))}
    schedule = pd.DataFrame(dict(date=dates, decision_at=dates+pd.Timedelta(hours=15),
                                entry_at=dates+pd.Timedelta(days=3, hours=9, minutes=30),
                                exit_at=dates+pd.Timedelta(days=10, hours=9, minutes=30)))
    labels = schedule.merge(pd.DataFrame(dict(symbol=symbols)), how="cross")
    labels["label_available_at"] = labels.exit_at + pd.Timedelta(hours=1)
    labels["ret"], labels["valid"] = 0., True
    monkeypatch.setattr(data, "_embeddings", lambda *a: ({k:v.copy() for k,v in old.items()}, {}))
    monkeypatch.setattr(data, "_training_rosters", lambda *a: (dates, rosters, scores, data._clock(schedule.decision_at), {}))
    monkeypatch.setattr(data, "_read", lambda root, rel, *a: labels.copy() if "labels.parquet" in rel else schedule.copy())
    monkeypatch.setattr(data, "_raw_execution", lambda *a: {k: np.ones((2, 3), bool) for k in ("entry_buy", "entry_sell", "exit_buy", "exit_sell")})
    monkeypatch.setattr(data, "_marks", lambda *a: dict(mark_returns=np.zeros((2, 3)), mark_mode=np.array([0, 1]),
                         elapsed_days=np.array([0., 4.229]), mark_valid=available.copy(), latest_mark_ns=np.zeros((2, 3), np.int64)))
    out = tmp_path / "panel"
    data.prepare_panel(tmp_path, out, "train", native_sides=("L",))
    result = data.load_panel(out, "train")
    np.testing.assert_array_equal(result["policy_score_L"], scores["L"])
    assert np.isnan(result["policy_score_S"]).all()
    for key in ("score", "h", "available"):
        np.testing.assert_array_equal(result[key], old[key])
    for side in ("L", "S"):
        np.testing.assert_array_equal(result[f"roster_{side}"], rosters[side])
        np.testing.assert_array_equal(result[f"teacher_{side}"], data._teacher(rosters[side], scores[side] * (1 if side == "L" else -1)))
        np.testing.assert_array_equal(result[f"returns_{side}"], np.zeros((2, 3)))
