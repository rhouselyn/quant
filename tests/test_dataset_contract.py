import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_dataset_snapshot import TZ, bridge_path_features, sessions_by_week, usable_bars, week_labels, sha256
from build_dataset_industry import visible_industries
from prepare_hierarchy_580_mon import path_features
from run_weekly_architecture import verify_v2_split
from quant_mvp.hierarchy_data import MARKET_FEATURES, arrays
from quant_mvp.hierarchy_engine import mask_weekly_inputs
from quant_mvp.hierarchy import HierarchicalRanker
from weekly_followup_queue import verify_job
from queue_dataset_bridge import gate_names_for


def test_exploratory_training_keeps_bridge_gate_and_formal_gates_stay_default():
    assert gate_names_for(None, False) == ['G_CAUSAL', 'G_LEDGER', 'G_BRIDGE']
    assert gate_names_for(None, True) == ['G_BRIDGE']
    assert gate_names_for(2, False) == []
    with pytest.raises(ValueError, match='full training budget'):
        gate_names_for(2, True)


def test_labels_skip_market_closure_and_do_not_shift_a_stock_open():
    weeks = sessions_by_week(pd.to_datetime(['2020-01-23', '2020-02-03', '2020-02-10']),
                             pd.date_range('2020-01-24', periods=4, freq='W-FRI'))
    bars = pd.DataFrame({'date': pd.to_datetime(['2020-02-03', '2020-02-10']),
                         'open': [10., 11.]})
    accepted = week_labels(weeks, bars, 'S', pd.Timestamp('2020-02-11', tz=TZ))
    assert accepted.iloc[0].entry_at == pd.Timestamp('2020-02-03 09:30', tz=TZ)
    assert accepted.iloc[0].ret == pytest.approx(np.log(1.1))
    assert accepted.iloc[1].censor_reason == 'market_closed'
    assert not week_labels(weeks, bars, 'S', pd.Timestamp('2020-02-10 18:00', tz=TZ)).valid.any()
    bars.loc[0, 'date'] = pd.Timestamp('2020-02-04')
    assert week_labels(weeks, bars, 'S', pd.Timestamp('2020-02-11', tz=TZ)).iloc[0].censor_reason == 'no_entry_open'


def test_rejects_zero_volume_placeholder_and_bad_range():
    bars = pd.DataFrame({'open': [10, 10, 10], 'close': [10, 10, 10], 'high': [11, 11, 9],
                         'low': [9, 9, 9], 'volume': [5, 0, 5], 'amount': [50, 0, 50]})
    assert usable_bars(bars).tolist() == [True, False, False]


def test_decision_calendar_keeps_sessions_in_partial_tail_week_for_labels():
    dates = pd.to_datetime(['2019-12-20', '2019-12-23', '2019-12-30'])
    anchors = pd.to_datetime(['2019-12-20', '2019-12-27'])
    weeks = sessions_by_week(dates, anchors)
    assert weeks.iloc[0].exit_date == pd.Timestamp('2019-12-30')
    assert weeks.iloc[1].entry_date == pd.Timestamp('2019-12-30')


def test_vectorized_path_features_match_legacy_on_traded_bars():
    days = pd.bdate_range('2020-01-01', periods=35).delete([3, 7, 20, 21])
    frame = pd.DataFrame({'date': days, 'open': 10. + np.arange(len(days)) / 8,
                          'close': 10. + np.arange(len(days)) / 9,
                          'amount': 100. + np.arange(len(days))})
    expected = path_features(frame, 'W-FRI')
    actual = bridge_path_features(frame)
    pd.testing.assert_frame_equal(actual, expected, check_names=False, check_freq=False)


def test_industry_late_revision_never_leaks_or_replaces_newer_known_effective_date():
    def stamps(values):
        return pd.DatetimeIndex(values).tz_localize(TZ)
    decisions = pd.DataFrame({'code': ['000001']*3,
                              'decision_at': stamps(['2010-01-01', '2020-01-01', '2025-01-01'])})
    events = pd.DataFrame({'code': ['000001']*2, 'industry_l1': ['11','22'],
                           'effective_at': stamps(['2000-01-01','2015-01-01']),
                           'available_at': stamps(['2023-01-01','2016-01-01'])})
    joined = visible_industries(decisions, events)
    assert joined.industry_l1.fillna('unknown').tolist() == ['unknown','22','22']


def test_v2_fits_and_selects_on_distinct_boundaries(tmp_path):
    dates = pd.date_range('2020-01-03', periods=5, freq='W-FRI')
    panel = pd.DataFrame({'date': dates, 'symbol': 'S', 'observed': True,
                          'x': [1., 3., 40., 50., 60.]})
    market = pd.DataFrame({key: np.arange(5.) for key in MARKET_FEATURES}).assign(date=dates)
    labels = pd.DataFrame({
        'date': dates, 'symbol': 'S', 'valid': True, 'ret': .05,
        'label_available_at': pd.DatetimeIndex([
            '2020-01-12', '2020-01-15', '2020-01-25', '2020-01-29', '2020-02-10'
        ]).tz_localize(TZ),
    })
    panel.to_parquet(tmp_path / 'weekly.parquet')
    labels.to_parquet(tmp_path / 'labels.parquet')
    market.to_csv(tmp_path / 'market.csv', index=False)
    pd.DataFrame({'symbol': ['S'], 'industry_id': [0]}).to_csv(tmp_path / 'universe.csv', index=False)
    cfg = dict(dataset_schema_version=2, feature_names=['x'], train_end=2,
               lookback=1, min_history_weeks=1, fit_cutoff='2020-01-15T00:00:00+08:00',
               selection_at='2020-01-29T00:00:00+08:00', cache_path=tmp_path/'weekly.parquet',
               labels_path=tmp_path/'labels.parquet', market_path=tmp_path/'market.csv',
               universe_path=tmp_path/'universe.csv')
    data = arrays(cfg)
    assert data[2][:, 0].tolist() == [True, False, True, False, False]
    assert data[9]['feature_mean'] == [2.]
    (tmp_path / 'labels.parquet').unlink()
    scores = arrays(dict(cfg, scores_only=True, frozen_preprocessing=data[9]))
    assert not scores[2].any()
    np.testing.assert_array_equal(scores[0], data[0])


def test_masking_protects_recent_and_carried_weeks():
    windows = torch.ones(2, 100, 8, 4)
    observed = torch.ones(windows.shape[:-1], dtype=torch.bool)
    observed[:, :, 2] = False
    groups = torch.tensor([[True, True, False, False], [False, False, True, True]])
    masked, changed = mask_weekly_inputs(windows, observed, groups, torch.Generator().manual_seed(42))
    assert changed.any() and not changed[:, :, -2:].any() and not changed[:, :, 2].any()
    assert torch.equal(masked == 0, changed) and torch.all(windows == 1)


def test_dev_snapshot_rejects_outer_dates_even_if_valid_end_is_early(tmp_path):
    dates = pd.date_range('2019-12-20', periods=4, freq='W-FRI')
    pd.DataFrame({'date': dates}).to_parquet(tmp_path/'sessions.parquet', index=False)
    cfg = dict(fit_cutoff='2019-12-25T00:00:00+08:00',
               selection_at='2020-01-01T00:00:00+08:00', outer_start='2020-01-01T00:00:00+08:00',
               train_end=1, valid_end=2)
    with pytest.raises(ValueError, match='outer range'):
        verify_v2_split(cfg, {'end_exclusive': '2020-01-12T00:00:00+08:00'}, tmp_path)
    pd.DataFrame({'date': dates[:2]}).to_parquet(tmp_path/'sessions.parquet', index=False)
    verify_v2_split(cfg, {'end_exclusive': '2020-01-01T00:00:00+08:00'}, tmp_path)


def test_queue_rejects_changed_input_or_gate(tmp_path):
    source = tmp_path / 'source'
    source.write_text('immutable')
    gate = tmp_path / 'gate.json'
    gate.write_text('{"pass": true, "snapshot_id": "one"}')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'files': {str(source): sha256(source)},
                                    'gates': {'gate.json': {'snapshot_id': 'one'}}}))
    job = {'cwd': str(tmp_path), 'hash_manifest': manifest.name}
    verify_job(tmp_path, job)
    gate.write_text('{"pass": false, "snapshot_id": "one"}')
    with pytest.raises(ValueError, match='gate rejected'):
        verify_job(tmp_path, job)
    source.write_text('modified')
    with pytest.raises(ValueError, match='hash differs'):
        verify_job(tmp_path, job)


def test_dated_industry_matches_frozen_static_and_unknown_has_no_sector():
    cfg = dict(temporal_encoder='attn', d_model=8, embedding_dim=8, n_features=2,
               n_layers=1, temporal_heads=2, attention_heads=2, global_layers=1,
               group_size=2, lookback=3, context_lengths=[3], market_tokens=1,
               relation_gate_init=0., freeze_relation_gates=True, cross_summary=True,
               industry_ids_path='test', unknown_industry_id=2)
    groups = torch.tensor([0, 0, 1, 1])
    model = HierarchicalRanker(cfg, groups).eval()
    model.cross_summary.weight.data.copy_(
        torch.cat([torch.eye(8), torch.zeros(8, 8)], dim=1))
    x, market = torch.rand(2, 4, 3, 2), torch.rand(2, 6)
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    dated = groups[None].expand(2, -1).clone()
    with torch.no_grad():
        old = model(x, None, market, valid)[2]
        new = model(x, None, market, valid, dated)[2]
        torch.testing.assert_close(old, new, atol=1e-6, rtol=1e-6)
        dated[0, :2] = 2
        temporal = model.encode(x)
        context = model._cross_summary_context(temporal, valid, dated)
        torch.testing.assert_close(context[0, :2], temporal[0, :2])
        assert not torch.equal(context[1, 0], temporal[1, 0])
