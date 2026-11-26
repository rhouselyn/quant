import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from quant_mvp import hierarchy_engine as engine
from quant_mvp.training_state import (atomic_torch_save, load_training_state, training_identity,
                                      require_committed_epochs)


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    rng = np.random.default_rng(21)
    weeks, stocks, features = 24, 12, 4
    available = np.ones((weeks, stocks), dtype=bool)
    data = (rng.normal(size=(weeks, stocks, features)).astype('float32'),
            rng.normal(0, .03, (weeks, stocks)).astype('float32'), available.copy(),
            rng.normal(size=(weeks, 6)).astype('float32'), available.copy(), available.copy(),
            pd.date_range('2010-01-01', periods=weeks, freq='W-FRI'),
            [f'S{i}' for i in range(stocks)], np.arange(stocks) // 4,
            dict(feature_names=['a', 'b', 'c', 'd'], availability='test'), None, None, None,
            None, available.copy(), None)
    cfg = dict(seed=42, dataset_schema_version=2, n_stocks=stocks, n_days=weeks, n_features=features,
               d_model=8, embedding_dim=8, n_layers=1, temporal_encoder='attn',
               dropout=.15, attention_heads=2, global_layers=1, encoder_chunk_size=12,
               market_features=6, activation_checkpointing=True,
               lookback=4, epochs=4, batch_size=3, train_end=16, valid_end=24,
               temporal_horizon=2, temporal_weight=.1, score_weight=1., rankic_weight=.5,
               temperature=.1, rankic_temperature=.05, extreme_frac=.2, ema_decay=.99,
               learning_rate=.001, weight_decay=.00001, long_top_n=3, transaction_cost_bps=10,
               save_epoch_checkpoints=True, save_epoch_scores=False,
               industry_classification='synthetic', universe_name='synthetic',
               universe_path=str(tmp_path/'inputs'/'universe.csv'), torch_num_threads=1,
               augmentation='mask_past_groups', augmentation_groups=[['a', 'b'], ['c', 'd']])
    monkeypatch.setattr(engine, 'arrays', lambda unused: data)
    return cfg, data


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('stage', ['freeze_input_linear', 'slow_first_block'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_epoch_resume_matches_continuous_training(tiny_training, tmp_path, monkeypatch, stage, device):
    cfg, _ = tiny_training
    cfg['research_stage'] = stage
    whole, resumed = tmp_path/'whole', tmp_path/'resumed'
    engine.train(cfg, whole, defer_test=True, device=device)
    save = engine.save_training_state

    def interrupt(*args, **kwargs):
        save(*args, **kwargs)
        if args[7] == 2:
            raise RuntimeError('simulated power interruption')

    monkeypatch.setattr(engine, 'save_training_state', interrupt)
    with pytest.raises(RuntimeError, match='simulated power'):
        engine.train(cfg, resumed, defer_test=True, device=device)
    monkeypatch.setattr(engine, 'save_training_state', save)
    # An interrupted later epoch may already have replaced these derived files.
    (resumed/'training_metrics.csv').write_text('corrupt', encoding='utf-8')
    (resumed/'newest.pt').write_bytes(b'corrupt')
    (resumed/'best.pt').write_bytes(b'corrupt')
    random.random(); np.random.random(); torch.rand(11)
    engine.train(cfg, resumed, defer_test=True, resume=resumed, device=device)
    a = torch.load(whole/'training_state.pt', weights_only=True)
    b = torch.load(resumed/'training_state.pt', weights_only=True)
    for key in ('model', 'optimizer', 'teacher', 'requires_grad', 'best', 'best_epoch', 'best_model',
                'torch_rng', 'numpy_rng', 'python_rng', 'cuda_rng', 'augmentation_rng'):
        assert_tree_equal(a[key], b[key])
    pd.testing.assert_frame_equal(pd.read_csv(whole/'training_metrics.csv').drop(columns='seconds'),
                                  pd.read_csv(resumed/'training_metrics.csv').drop(columns='seconds'),
                                  check_exact=True)
    pd.testing.assert_frame_equal(pd.read_parquet(whole/'validation_predictions.parquet'),
                                  pd.read_parquet(resumed/'validation_predictions.parquet'), check_exact=True)
    for epoch in range(1, 5):
        assert_tree_equal(torch.load(whole/f'epoch_{epoch}.pt', weights_only=True),
                          torch.load(resumed/f'epoch_{epoch}.pt', weights_only=True))


def test_resume_rejects_drift_and_weight_only_runs(tiny_training, tmp_path):
    cfg, data = tiny_training
    cfg['epochs'] = 1
    run = tmp_path/'run'
    engine.train(cfg, run, defer_test=True, device='cpu')
    identity = training_identity(cfg, data, torch.device('cpu'))
    path = run/'training_state.pt'
    assert load_training_state(path, dict(cfg, epochs=3), identity)['completed_epochs'] == 1
    before = (run/'config.yaml').read_bytes()
    with pytest.raises(ValueError, match='config differs'):
        engine.train(dict(cfg, learning_rate=.1), run, defer_test=True, resume=run, device='cpu')
    assert (run/'config.yaml').read_bytes() == before
    with pytest.raises(ValueError, match='cannot reduce'):
        load_training_state(path, dict(cfg, epochs=0), identity)
    data[0][0, 0, 0] += 1
    with pytest.raises(ValueError, match='data, source or runtime'):
        engine.train(cfg, run, defer_test=True, resume=run, device='cpu')
    path.unlink()
    with pytest.raises(ValueError, match='weight-only'):
        engine.train(cfg, run, defer_test=True, resume=run, device='cpu')


def test_v2_resume_never_evaluates_test_in_training(tiny_training, tmp_path):
    cfg, _ = tiny_training
    with pytest.raises(ValueError, match='isolated scoring'):
        engine.train(cfg, tmp_path/'run', defer_test=False, device='cpu')


def test_extension_matches_original_larger_budget(tiny_training, tmp_path):
    cfg, _ = tiny_training
    cfg['research_stage'] = 'slow_first_block'
    whole, extended = tmp_path/'whole', tmp_path/'extended'
    engine.train(cfg, whole, defer_test=True, device='cpu')
    engine.train(dict(cfg, epochs=2), extended, defer_test=True, device='cpu')
    engine.train(cfg, extended, defer_test=True, resume=extended, device='cpu')
    a = torch.load(whole/'training_state.pt', weights_only=True)
    b = torch.load(extended/'training_state.pt', weights_only=True)
    for key in ('model', 'optimizer', 'teacher', 'best_epoch', 'augmentation_rng'):
        assert_tree_equal(a[key], b[key])
    assert json.loads(b['config_json'])['epochs'] == 4


def test_failed_save_preserves_committed_checkpoint(tmp_path, monkeypatch):
    path = tmp_path/'training_state.pt'
    atomic_torch_save({'epoch': 1}, path)

    def fail(value, stream):
        stream.write(b'incomplete')
        raise OSError('disk full')

    monkeypatch.setattr(torch, 'save', fail)
    with pytest.raises(OSError, match='disk full'):
        atomic_torch_save({'epoch': 2}, path)
    assert torch.load(path, weights_only=True) == {'epoch': 1}


def test_torn_legacy_parquet_write_can_resume(tiny_training, tmp_path, monkeypatch):
    cfg, _ = tiny_training
    cfg.update(dataset_schema_version=1, save_epoch_scores=True, epochs=3, valid_end=20)
    whole, resumed = tmp_path/'whole', tmp_path/'resumed'
    engine.train(cfg, whole, defer_test=True, device='cpu')
    write = pd.DataFrame.to_parquet

    def fail(frame, path, *args, **kwargs):
        if Path(path) == resumed/'epoch_scores.parquet.tmp' and frame.epoch.max() == 2:
            Path(path).write_bytes(b'torn parquet')
            raise OSError('interrupted parquet write')
        return write(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, 'to_parquet', fail)
    with pytest.raises(OSError, match='interrupted parquet'):
        engine.train(cfg, resumed, defer_test=True, device='cpu')
    assert pd.read_parquet(resumed/'epoch_scores.parquet').epoch.max() == 1
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', write)
    engine.train(cfg, resumed, defer_test=True, resume=resumed, device='cpu')
    assert_tree_equal(torch.load(whole/'newest.pt', weights_only=True),
                      torch.load(resumed/'newest.pt', weights_only=True))
    for name in ('epoch_scores', 'val_scores', 'final_bar_scores'):
        pd.testing.assert_frame_equal(pd.read_parquet(whole/f'{name}.parquet'),
                                      pd.read_parquet(resumed/f'{name}.parquet'), check_exact=True)


def test_scoring_rejects_uncommitted_new_run_epochs(tmp_path):
    require_committed_epochs(tmp_path, [1, 2])  # historical weight-only archive
    (tmp_path/'config.initial.yaml').write_text('epochs: 2', encoding='utf-8')
    with pytest.raises(ValueError, match='no committed'):
        require_committed_epochs(tmp_path, [1])
    atomic_torch_save({'completed_epochs': 1}, tmp_path/'training_state.pt')
    require_committed_epochs(tmp_path, [1])
    with pytest.raises(ValueError, match='not committed'):
        require_committed_epochs(tmp_path, [1, 2])


def test_runner_exposes_resume():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_weekly_architecture import parse_args
    assert parse_args(['train', '--cfg', 'cfg.yaml', '--run', 'run', '--resume']).resume
