"""Train fixed 2010 pair encoders and export their causal, fixed-coordinate vectors."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.financial_return import build_model, training_anchors
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import make_batch
from quant_mvp.training_state import require_committed_epochs
from r1111_common import sha256

visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from replay_tail_rerank import STANDARD, TAPE, snapshot, phase_proxy
if visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = visibility

OUT = ROOT / 'outputs/pair_backbone_rerank_v1'
SOURCE = ROOT / 'outputs/tail_rerank_v1/oof_source.parquet'
ARMS = ('PAIR_ADD', 'PAIR_REPLACE')
CUTOFF = pd.Timestamp('2010-01-01', tz='Asia/Shanghai')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


@contextmanager
def gpu_lock(device):
    path = ROOT / 'outputs/dataset_v2/gpu.lock'
    token = dict(pid=os.getpid(), task='pair_backbone_vectors')
    if device.type == 'cuda':
        with path.open('x', encoding='utf-8') as handle:
            json.dump(token, handle)
    try:
        yield
    finally:
        if device.type == 'cuda' and path.exists():
            assert json.loads(path.read_text()) == token
            path.unlink()


def configuration(arm):
    parent = ROOT / 'outputs/backbone_pair_v1/runs' / f'research_{arm}_F0_s42_a1'
    cfg = yaml.safe_load((parent / 'config.yaml').read_text(encoding='utf-8'))
    dates = pd.DatetimeIndex(pd.read_parquet(Path(cfg['cache_path']).with_name('sessions.parquet')).date)
    cut = int(dates.searchsorted(CUTOFF.tz_localize(None)))
    expected = (.1, .5) if arm == 'PAIR_ADD' else (.5, 0.)
    assert (cfg['random_pair_weight'], cfg['rankic_weight']) == expected
    cfg.update(fit_cutoff=CUTOFF.isoformat(), train_end=cut, valid_end=cut + 1,
               epochs=8, seed=42, save_epoch_checkpoints=True, save_epoch_scores=False)
    return cfg


def prepare_encoder(arm, device):
    batch = OUT / arm
    batch.mkdir(parents=True, exist_ok=True)
    cfg = configuration(arm)
    cfg_path = batch / 'config_encoder2010.yaml'
    for path in (cfg_path, batch / 'base_dev.yaml'):
        if path.exists():
            assert yaml.safe_load(path.read_text(encoding='utf-8')) == cfg
        else:
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    identity = {str(path): sha256(path) for path in [Path(__file__), SOURCE,
                Path(cfg['snapshot_manifest']), *sorted((ROOT / 'src/quant_mvp').glob('*.py'))]}
    identity_path = batch / 'input_manifest.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    else:
        write(identity_path, identity)
    run = batch / 'runs/encoder2010'
    if not (run / 'epoch_8.pt').exists():
        args = [sys.executable, '-u', str(ROOT / 'scripts/run_weekly_architecture.py'), 'train',
                '--root', str(batch), '--dev-data', str(Path(cfg['cache_path']).parent),
                '--cfg', str(cfg_path), '--run', str(run), '--device', device.type]
        if (run / 'training_state.pt').exists():
            args.append('--resume')
        subprocess.run(args, cwd=ROOT, check=True)
    require_committed_epochs(run, list(range(1, 9)))
    assert yaml.safe_load((run / 'config.yaml').read_text()) == cfg
    data = arrays(cfg)
    anchors = training_anchors(cfg, data[2], data[4])
    reserve = max(cfg['temporal_horizon'], cfg['common_training_horizon'])
    assert len(anchors) and anchors.max() + reserve < cfg['train_end']
    assert pd.Timestamp(data[6][anchors.max() + reserve]) < CUTOFF.tz_localize(None)
    write(batch / 'encoder_manifest.json', dict(cutoff=CUTOFF.isoformat(),
          training_anchors=len(anchors), last_auxiliary_anchor=str(data[6][anchors.max() + reserve]),
          encoder_sha256=sha256(run / 'epoch_8.pt'), preprocessing_sha256=sha256(run / 'preprocessing.json')))


@torch.no_grad()
def export(arm, phase, device):
    batch = OUT / arm
    run = batch / 'runs/encoder2010'
    if phase == 'test':
        # The reranker must be selected before any held-period vectors are exported.
        assert (batch / 'report/validation_lock.json').exists(), 'Reranker selection lock is missing'
    require_committed_epochs(run, [8])
    cfg = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
    directory = Path(cfg['cache_path']).parent if phase == 'train' else STANDARD / 'snapshots' / (
        'validation' if phase == 'validation' else 'history')
    identity = dict(encoder_sha256=sha256(run / 'epoch_8.pt'),
                    preprocessing_sha256=sha256(run / 'preprocessing.json'),
                    snapshot_sha256=sha256(directory / 'manifest.json'),
                    source_sha256=sha256(Path(__file__)), oof_source_sha256=sha256(SOURCE))
    target = batch / 'vectors' / f'{phase}.parquet'
    manifest_path = target.with_suffix('.json')
    if target.exists():
        cached = json.loads(manifest_path.read_text())
        assert all(cached[key] == value for key, value in identity.items())
        assert cached['output_sha256'] == sha256(target)
        return
    if phase == 'train':
        source = pd.read_parquet(SOURCE)
        days = pd.DatetimeIndex(sorted(source.date.unique()))
        assert len(days) == 410 and (pd.to_datetime(source.decision_at, utc=True) >= CUTOFF).all()
    else:
        _, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                      TAPE.with_name('eligibility.parquet'), phase=phase)
        days = pd.DatetimeIndex(schedule.date)
        assert len(days) == (153 if phase == 'validation' else 297)
    pre = json.loads((run / 'preprocessing.json').read_text())
    cfg.update(cache_path=str(directory / 'weekly.parquet'), market_path=str(directory / 'market_features.csv'),
               universe_path=str(directory / 'universe.csv'), scores_only=True, frozen_preprocessing=pre)
    data = arrays(cfg)
    dates, symbols = pd.DatetimeIndex(data[6]), np.asarray(data[7])
    model = build_model(cfg, data[8], data[9]).to(device).eval()
    model.load_state_dict(torch.load(run / 'epoch_8.pt', map_location=device, weights_only=True))
    model.requires_grad_(False)
    rows = []
    for start in range(0, len(days), 4):
        indices = dates.get_indexer(days[start:start + 4])
        assert (indices >= 0).all()
        _, z, score, _ = model(*make_batch(data, indices, cfg, device))
        torch.testing.assert_close(model.score(z).squeeze(-1), score)
        z, score = z.cpu().numpy(), score.cpu().numpy()
        for row, index in enumerate(indices):
            keep = data[4][index]
            frame = pd.DataFrame(z[row, keep], columns=[f'z{k}' for k in range(128)])
            frame['date'], frame['symbol'], frame['encoder_score'] = dates[index], symbols[keep], score[row, keep]
            rows.append(frame)
        if start % 100 == 0:
            print(arm, phase, start, len(days), flush=True)
    frame = pd.concat(rows, ignore_index=True)
    assert not frame.duplicated(['date', 'symbol']).any()
    assert np.isfinite(frame[[f'z{k}' for k in range(128)]].to_numpy()).all()
    assert frame.date.nunique() == len(days)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial.parquet')
    frame.to_parquet(temporary, index=False)
    temporary.replace(target)
    write(manifest_path, dict(**identity, rows=len(frame), weeks=len(days), output_sha256=sha256(target)))


def self_check():
    for arm in ARMS:
        cfg = configuration(arm)
        assert cfg['fit_cutoff'] == CUTOFF.isoformat() and cfg['valid_end'] == cfg['train_end'] + 1
        assert cfg['epochs'] == 8 and cfg['seed'] == 42
    print('self-check passed: two fixed objectives, 2010 cutoff, unchanged eight-epoch budget', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--export-test', choices=ARMS)
    action.add_argument('--self-check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.self_check:
        self_check()
    else:
        device = torch.device(args.device)
        with gpu_lock(device):
            if args.prepare:
                for arm in ARMS:
                    prepare_encoder(arm, device)
                    for phase in ('train', 'validation'):
                        export(arm, phase, device)
            else:
                export(args.export_test, 'test', device)
