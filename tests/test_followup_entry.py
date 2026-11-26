"""Followup-batch entry and CS-split tests (followup runbook §1.1/§4.1).

Covers the runbook's required case: the history export must only write the
new ``--out`` directory — a rerun must never rewrite a legacy run's
``dev_scores.parquet`` — plus the CS ``cross_summary_parts`` validation and
leave-one-out semantics on a 3-stock / 2-industry CPU case with an invalid
position.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import run_weekly_architecture as entry
from quant_mvp.hierarchy import HierarchicalRanker

SYMBOLS = np.array(["000001.SZ", "000002.SZ", "600000.SH"])


def fake_arrays(dates):
    """Minimal 3-stock arrays() substitute exposing the tuple slots the entry
    script reads (X, y, valid_y, M, available, observed, dates, symbols, ids)."""
    n = len(dates)

    def factory(cfg):
        shape = (n, len(SYMBOLS))
        n_features = int(cfg.get("n_features", 3))
        return (np.zeros(shape + (n_features,), dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
                np.ones(shape, dtype=bool),
                np.zeros(shape + (n_features,), dtype=np.float32),
                np.ones(shape, dtype=bool),
                np.ones(shape, dtype=bool),
                dates, SYMBOLS.copy(), np.array([0, 0, 1]), {}, None, None, None)
    return factory


def predict_frame(dates=("2018-01-05", "2018-01-12")):
    return pd.DataFrame({"date": list(dates),
                         "symbol": ["000001.SZ", "000002.SZ"],
                         "score": [0.1, -0.2],
                         "realized_return": [0.0, 0.0],
                         "rank_ic": [0.0, 0.0],
                         "tradable": [True, True]})


def make_batch(tmp, name="B0_s42_a1", seed=42):
    batch = tmp / "batch"
    dev = batch / "dev_data"
    (batch / "registry").mkdir(parents=True)
    dev.mkdir(parents=True)
    (batch / "base_dev.yaml").write_text(yaml.safe_dump({"seed": seed}), encoding="utf-8")
    key = (dev / "weekly.parquet").as_posix()
    (batch / "registry/data_sha256.json").write_text(json.dumps({key: "0" * 64}), encoding="utf-8")
    cfg = dict(seed=seed, save_epoch_checkpoints=True, save_epoch_scores=False,
               cache_path=str(dev / "weekly.parquet"),
               market_path=str(dev / "market_features.csv"),
               universe_path=str(dev / "universe.csv"))
    cfg_path = batch / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = batch / "runs" / name
    run.mkdir(parents=True)
    return batch, dev, cfg_path, run, cfg


def mock_model(*args, **kwargs):
    return mock.MagicMock()


class HistoryExportIsolationTests(unittest.TestCase):
    def test_history_scores_writes_only_new_dir(self):
        """§1.1: the history export writes only --out; the run dir's
        dev_scores.parquet is never created or rewritten."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # weekly calendar with the frozen history anchor at index 1096
            dates = pd.DatetimeIndex([pd.Timestamp("2021-01-08") + pd.Timedelta(weeks=i - 1096)
                                      for i in range(1100)])
            batch, dev, cfg_path, run, cfg = make_batch(tmp)
            for epoch in (2, 3):
                (run / f"epoch_{epoch}.pt").write_bytes(b"ckpt")
            sentinel = run / "dev_scores.parquet"
            sentinel.write_bytes(b"original-scores")
            out = batch / "eval" / "history_TEST"
            rename = Path.rename
            attempts = []

            def transient_lock(path, target):
                attempts.append(path)
                if len(attempts) == 1:
                    raise PermissionError('temporary Windows file lock')
                return rename(path, target)

            with mock.patch.object(entry, "arrays", fake_arrays(dates)), \
                 mock.patch.object(entry, "HierarchicalRanker", mock_model), \
                 mock.patch.object(entry, "predict", lambda *a, **k: predict_frame()), \
                 mock.patch("torch.load", return_value={}), \
                 mock.patch("pandas.read_parquet",
                            return_value=pd.DataFrame({"date": dates})), \
                 mock.patch.object(entry, "sys", mock.Mock(platform="win32")), \
                 mock.patch.object(Path, "rename", transient_lock), \
                 mock.patch.object(entry.time, "sleep"):
                entry.main(["history-scores", "--cfg", str(cfg_path), "--run", str(run),
                            "--out", str(out), "--epochs", "2", "3", "--device", "cpu"])
            self.assertEqual(len(attempts), 2)
            self.assertTrue((out / "history_scores.parquet").exists())
            meta = json.loads((out / "history_meta.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["locked"])
            self.assertEqual(meta["epochs"], [2, 3])
            self.assertEqual(sentinel.read_bytes(), b"original-scores")
            self.assertFalse(out.with_suffix(out.suffix + ".partial").exists())

    def test_scores_stage_still_writes_run_dir(self):
        """Dispatch sanity: the scores stage keeps writing the run dir's
        dev_scores.parquet (the §1.1 fix must not break the normal path)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dates = pd.DatetimeIndex(pd.date_range("2018-01-05", periods=10, freq="7D"))
            batch, dev, cfg_path, run, cfg = make_batch(tmp, name="TEST_s42_a1")
            for epoch in (1, 2):
                (run / f"epoch_{epoch}.pt").write_bytes(b"ckpt")
            cfg_path.write_text(yaml.safe_dump({**cfg, "epochs": 2, "train_end": 5,
                                                "valid_end": 8}), encoding="utf-8")
            with mock.patch.object(entry, "arrays", fake_arrays(dates)), \
                 mock.patch.object(entry, "HierarchicalRanker", mock_model), \
                 mock.patch.object(entry, "predict",
                                   lambda *a, **k: predict_frame(("2018-01-05", "2018-01-12"))), \
                 mock.patch.object(entry, "build_model", mock_model), \
                 mock.patch("torch.load", return_value={}):
                entry.main(["scores", "--cfg", str(cfg_path), "--run", str(run),
                            "--root", str(batch), "--device", "cpu"])
            self.assertTrue((run / "dev_scores.parquet").exists())
            trials = pd.read_csv(batch / "trials.csv")
            self.assertEqual(trials.iloc[0]["arm"], "TEST_s42")
            self.assertEqual(str(trials.iloc[0]["attempt"]), "1")

    def test_log_trial_dedup_and_columns(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            batch, dev, cfg_path, run, cfg = make_batch(tmp, name="CS_industry_s42_a1")
            cfg["seed"] = 42
            args = entry.parse_args(["scores", "--cfg", str(cfg_path), "--run", str(run)])
            entry.log_trial(batch, dev, args, cfg, "scores", reason="1s")
            frame = pd.read_csv(batch / "trials.csv")
            self.assertEqual(list(frame.columns), entry.TRIAL_COLUMNS)
            self.assertEqual(frame.iloc[0]["arm"], "CS_industry_s42")
            self.assertEqual(str(frame.iloc[0]["attempt"]), "1")
            self.assertEqual(frame.iloc[0]["seed"], 42)
            entry.log_trial(batch, dev, args, cfg, "scores", reason="2s")
            frame = pd.read_csv(batch / "trials.csv")
            self.assertEqual(len(frame), 1)
            self.assertEqual(frame.iloc[0]["reason"], "2s")


class CrossSummaryPartsTests(unittest.TestCase):
    @staticmethod
    def cs_cfg(parts):
        cfg = dict(n_features=3, d_model=16, embedding_dim=16, n_layers=1, dropout=0.,
                   attention_heads=4, global_layers=2, encoder_chunk_size=6,
                   temporal_encoder="attn", market_features=6, cross_summary=True,
                   lookback=8)
        if parts is not None:
            cfg["cross_summary_parts"] = parts
        return cfg

    def test_parts_validation(self):
        ids = torch.tensor([0, 0, 1])
        with self.assertRaises(ValueError):   # parts without the CS arm
            HierarchicalRanker(dict(self.cs_cfg(None), cross_summary=False,
                                    cross_summary_parts=["industry"]), ids)
        with self.assertRaises(ValueError):   # unknown member
            HierarchicalRanker(self.cs_cfg(["sector"]), ids)
        with self.assertRaises(ValueError):   # duplicates
            HierarchicalRanker(self.cs_cfg(["industry", "industry"]), ids)
        with self.assertRaises(ValueError):   # empty
            HierarchicalRanker(self.cs_cfg([]), ids)
        self.assertEqual(HierarchicalRanker(self.cs_cfg(None), ids).cross_summary_parts,
                         ("industry", "market"))
        self.assertEqual(HierarchicalRanker(self.cs_cfg(["market"]), ids).cross_summary_parts,
                         ("market",))

    def test_zero_init_full_cs_matches_no_cs_baseline(self):
        """§4.1: zero-init projection — the full CS arm starts as the exact
        baseline, and the parts default keeps the original CS layout."""
        ids = torch.tensor([0, 0, 1])
        torch.manual_seed(42)
        full = HierarchicalRanker(self.cs_cfg(None), ids).eval()
        plain_cfg = self.cs_cfg(None)
        del plain_cfg["cross_summary"]
        torch.manual_seed(42)
        plain = HierarchicalRanker(plain_cfg, ids).eval()
        missing, unexpected = plain.load_state_dict(full.state_dict(), strict=False)
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, ["cross_summary.weight"])
        h = torch.randn(1, 3, 16)
        market = torch.randn(1, 6)
        valid = torch.tensor([[True, True, False]])
        _, expected, _ = plain.relate(h, market, valid)
        _, actual, _ = full.relate(h, market, valid)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    @staticmethod
    def _isolated_cs(parts, ids, part):
        """CS model whose projection reads out exactly one summary part: with
        part='industry' the delta is the sector summary, 'market' the market
        mean (all other weight blocks are zero)."""
        torch.manual_seed(7)
        model = HierarchicalRanker(CrossSummaryPartsTests.cs_cfg(parts), ids).eval()
        with torch.no_grad():
            model.cross_summary.weight.zero_()
            block = 0 if part == "industry" else 16
            model.cross_summary.weight[:, block:block + 16] = torch.eye(16)
        return model

    @staticmethod
    def _context_delta(model, h, valid):
        with torch.no_grad():
            out = model._cross_summary_context(h, valid, model.industry_ids)
        return out - h

    def test_leave_one_out_semantics(self):
        """§4.1 CPU case: single-stock industry summary is zero, a masked stock
        enters nobody's summary, and the market summary excludes the self."""
        h = torch.randn(1, 3, 16)
        valid_all = torch.ones(1, 3, dtype=torch.bool)
        ids = torch.tensor([0, 1, 1])   # stock 0 alone in industry 0
        sector = self._context_delta(self._isolated_cs(None, ids, "industry"), h, valid_all)
        torch.testing.assert_close(sector[0, 0], torch.zeros(16), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(sector[0, 1], h[0, 2], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(sector[0, 2], h[0, 1], atol=1e-6, rtol=1e-5)
        market = self._context_delta(self._isolated_cs(None, ids, "market"), h, valid_all)
        torch.testing.assert_close(market[0, 0], (h[0, 1] + h[0, 2]) / 2, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(market[0, 1], (h[0, 0] + h[0, 2]) / 2, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(market[0, 2], (h[0, 0] + h[0, 1]) / 2, atol=1e-6, rtol=1e-5)

    def test_masked_stock_enters_nobody(self):
        h = torch.randn(1, 3, 16)
        valid = torch.tensor([[True, True, False]])   # stock 2 masked
        ids = torch.tensor([0, 0, 1])
        sector = self._context_delta(self._isolated_cs(None, ids, "industry"), h, valid)
        market = self._context_delta(self._isolated_cs(None, ids, "market"), h, valid)
        # the masked stock's sector summary is zero (no available peer left);
        # its market summary is the LOO mean of the available stocks — well
        # defined but never used downstream because the stock stays masked.
        torch.testing.assert_close(sector[0, 2], torch.zeros(16), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(market[0, 2], (h[0, 0] + h[0, 1]) / 2, atol=1e-6, rtol=1e-5)
        # stock 1's industry has one other member (stock 0)
        torch.testing.assert_close(sector[0, 1], h[0, 0], atol=1e-6, rtol=1e-5)
        # market LOO over the available pair only
        torch.testing.assert_close(market[0, 0], h[0, 1], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(market[0, 1], h[0, 0], atol=1e-6, rtol=1e-5)
        # perturbing the masked stock's embedding changes nobody's summary
        h2 = h.clone()
        h2[0, 2] += 100.0
        for part in ("industry", "market"):
            full = self._isolated_cs(None, ids, part)
            torch.testing.assert_close(self._context_delta(full, h2, valid)[0, :2],
                                       self._context_delta(full, h, valid)[0, :2],
                                       atol=1e-6, rtol=1e-5)

    def test_own_embedding_does_not_change_own_summary(self):
        h = torch.randn(1, 3, 16)
        valid = torch.ones(1, 3, dtype=torch.bool)
        ids = torch.tensor([0, 0, 1])
        h_pert = h.clone()
        h_pert[0, 1] += 5.0
        for part in ("industry", "market"):
            full = self._isolated_cs(None, ids, part)
            torch.testing.assert_close(self._context_delta(full, h_pert, valid)[0, 1],
                                       self._context_delta(full, h, valid)[0, 1],
                                       atol=1e-6, rtol=1e-5)

    def test_split_parts_zero_the_disabled_summary(self):
        """§4.1: with market disabled the market summary is an exact zero while
        the industry summary is unchanged (and vice versa)."""
        h = torch.randn(1, 3, 16)
        valid = torch.tensor([[True, True, False]])
        ids = torch.tensor([0, 0, 1])
        for kept, dropped in (("industry", "market"), ("market", "industry")):
            only = self._isolated_cs([kept], ids, dropped)
            torch.testing.assert_close(self._context_delta(only, h, valid),
                                       torch.zeros(1, 3, 16), atol=1e-6, rtol=1e-5)
            full = self._isolated_cs(None, ids, kept)
            split = self._isolated_cs([kept], ids, kept)
            torch.testing.assert_close(self._context_delta(split, h, valid),
                                       self._context_delta(full, h, valid),
                                       atol=1e-6, rtol=1e-5)

    def test_legacy_cs_checkpoint_strict_loads(self):
        """§4.1: both parts enabled — the original CS run's checkpoints
        strict-load into the default (industry+market) model."""
        ckpt = root / "outputs/weekly_architecture_v1/runs/CS_s42/epoch_2.pt"
        if not ckpt.exists():
            self.skipTest("legacy CS run missing")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        cfg = yaml.safe_load((ckpt.parent / "config.yaml").read_text(encoding="utf-8"))
        model = HierarchicalRanker(cfg, state["industry_ids"].numpy())
        model.load_state_dict(state, strict=True)   # must not raise
        self.assertEqual(model.cross_summary_parts, ("industry", "market"))


if __name__ == "__main__":
    unittest.main()
