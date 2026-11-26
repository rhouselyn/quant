"""Rolling OOF vectors expressed against identical, pre-2010 input anchors."""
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

OUT = ROOT / 'outputs/rolling_anchor_rerank_v1'
SOURCE = ROOT / 'outputs/tail_rerank_v1/oof_source.parquet'
ARMS = ('B0', 'PAIR_ADD', 'PAIR_REPLACE')
FINAL = {'B0': ROOT / 'outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1'}
FINAL.update({a: ROOT / 'outputs/backbone_pair_v1/runs' / f'research_{a}_F0_s42_a1'
              for a in ARMS[1:]})
EARLY = {'B0': ROOT / 'outputs/tail_rerank_v1/oof_2010'}
EARLY.update({a: ROOT / 'outputs/pair_backbone_rerank_v1' / a / 'runs/encoder2010'
              for a in ARMS[1:]})
MIDDLE = {'B0': ROOT / 'outputs/tail_rerank_v1/oof_2014'}
MIDDLE.update({a: OUT / a / 'runs/encoder2014' for a in ARMS[1:]})


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


@contextmanager
def gpu_lock(device):
    path = ROOT / 'outputs/dataset_v2/gpu.lock'
    token = dict(pid=os.getpid(), task='rolling_anchor_vectors')
    if device.type == 'cuda':
        with path.open('x', encoding='utf-8') as handle:
            json.dump(token, handle)
    try:
        yield
    finally:
        if device.type == 'cuda' and path.exists():
            assert json.loads(path.read_text()) == token
            path.unlink()


def cfg_for(run):
    return yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))


def model_identity(run):
    cfg = cfg_for(run)
    return dict(run=str(run), cutoff=cfg['fit_cutoff'],
                checkpoint_sha256=sha256(run / 'epoch_8.pt'),
                preprocessing_sha256=sha256(run / 'preprocessing.json'),
                config_sha256=sha256(run / 'config.yaml'))


def inference_data(run, directory):
    cfg = cfg_for(run)
    pre = json.loads((run / 'preprocessing.json').read_text())
    cfg.update(cache_path=str(directory / 'weekly.parquet'),
               market_path=str(directory / 'market_features.csv'),
               universe_path=str(directory / 'universe.csv'),
               scores_only=True, frozen_preprocessing=pre)
    return cfg, arrays(cfg)


def anchor_keys():
    cfg = cfg_for(EARLY['B0'])
    directory = Path(cfg['cache_path']).parent
    _, data = inference_data(EARLY['B0'], directory)
    dates, symbols = pd.DatetimeIndex(data[6]), np.asarray(data[7])
    eligible = data[4].copy()
    eligible &= ((dates >= '2008-01-01') & (dates < '2010-01-01'))[:, None]
    candidates = np.argwhere(eligible)
    chosen = candidates[np.random.default_rng(42).choice(len(candidates), 128, replace=False)]
    frame = pd.DataFrame(dict(date=dates[chosen[:, 0]], symbol=symbols[chosen[:, 1]]))
    frame = frame.sort_values(['date', 'symbol']).reset_index(drop=True)
    assert len(frame) == 128 and not frame.duplicated().any()
    assert frame.date.lt(pd.Timestamp('2010-01-01')).all()
    path = OUT / 'anchor_keys.csv'
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        cached = pd.read_csv(path, parse_dates=['date'])
        pd.testing.assert_frame_equal(cached, frame)
    else:
        frame.to_csv(path, index=False)
    return frame


def prepare_encoder(arm, device):
    batch = OUT / arm
    batch.mkdir(parents=True, exist_ok=True)
    cfg = cfg_for(FINAL[arm])
    dates = pd.DatetimeIndex(pd.read_parquet(Path(cfg['cache_path']).with_name('sessions.parquet')).date)
    cutoff = pd.Timestamp('2014-01-01', tz='Asia/Shanghai')
    cut = int(dates.searchsorted(cutoff.tz_localize(None)))
    cfg.update(fit_cutoff=cutoff.isoformat(), train_end=cut, valid_end=cut + 1,
               epochs=8, seed=42, save_epoch_checkpoints=True, save_epoch_scores=False)
    for path in (batch / 'config_encoder2014.yaml', batch / 'base_dev.yaml'):
        if path.exists():
            assert yaml.safe_load(path.read_text()) == cfg
        else:
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    identity_paths = [Path(__file__), SOURCE, OUT / 'anchor_keys.csv', Path(cfg['snapshot_manifest']),
                      *sorted((ROOT / 'src/quant_mvp').glob('*.py'))]
    identity = {str(path): sha256(path) for path in identity_paths}
    manifest = batch / 'input_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == identity
    else:
        write(manifest, identity)
    run = MIDDLE[arm]
    if not (run / 'epoch_8.pt').exists():
        args = [sys.executable, '-u', str(ROOT / 'scripts/run_weekly_architecture.py'), 'train',
                '--root', str(batch), '--dev-data', str(Path(cfg['cache_path']).parent),
                '--cfg', str(batch / 'config_encoder2014.yaml'), '--run', str(run),
                '--device', device.type]
        if (run / 'training_state.pt').exists():
            args.append('--resume')
        subprocess.run(args, check=True, cwd=ROOT)
    require_committed_epochs(run, range(1, 9))
    assert cfg_for(run) == cfg
    data = arrays(cfg)
    anchors = training_anchors(cfg, data[2], data[4])
    reserve = max(cfg['temporal_horizon'], cfg['common_training_horizon'])
    assert anchors.max() + reserve < cut
    assert pd.Timestamp(data[6][anchors.max() + reserve]) < cutoff.tz_localize(None)
    write(batch / 'encoder2014_manifest.json', dict(**model_identity(run),
          training_anchors=len(anchors), last_auxiliary_anchor=str(data[6][anchors.max() + reserve])))
    return run


@torch.no_grad()
def project_run(run, directory, days, anchors, device, cache_prefix):
    cfg, data = inference_data(run, directory)
    dates, symbols = pd.DatetimeIndex(data[6]), pd.Index(data[7])
    model = build_model(cfg, data[8], data[9]).to(device).eval()
    model.load_state_dict(torch.load(run / 'epoch_8.pt', map_location=device, weights_only=True))
    model.requires_grad_(False)
    anchor_vectors = np.empty((128, 128), dtype=np.float32)
    anchor_rows = anchors.assign(position=np.arange(len(anchors)))
    for day, selected in anchor_rows.groupby('date', sort=True):
        t = dates.get_loc(day)
        indices = symbols.get_indexer(selected.symbol)
        assert (indices >= 0).all() and data[4][t, indices].all()
        _, z, score, _ = model(*make_batch(data, [t], cfg, device))
        torch.testing.assert_close(model.score(z).squeeze(-1), score)
        anchor_vectors[selected.position] = torch.nn.functional.normalize(z[0, indices], dim=-1).cpu().numpy()
    cache_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_prefix.with_suffix('.npy'), anchor_vectors)
    rows = []
    anchor_tensor = torch.tensor(anchor_vectors, device=device)
    for start in range(0, len(days), 4):
        ts = dates.get_indexer(days[start:start + 4])
        assert (ts >= 0).all()
        _, z, score, _ = model(*make_batch(data, ts, cfg, device))
        torch.testing.assert_close(model.score(z).squeeze(-1), score)
        kernel = torch.nn.functional.normalize(z, dim=-1) @ anchor_tensor.T
        kernel, score = kernel.cpu().numpy(), score.cpu().numpy()
        for j, t in enumerate(ts):
            mask = data[4][t]
            frame = pd.DataFrame(kernel[j, mask], columns=[f'z{k}' for k in range(128)])
            frame['date'], frame['symbol'], frame['encoder_score'] = dates[t], symbols[mask], score[j, mask]
            frame['fold_cutoff'] = cfg['fit_cutoff']
            rows.append(frame)
        if start % 100 == 0:
            print(run.parent.parent.name, run.name, 'anchor features', start, len(days), flush=True)
    return pd.concat(rows, ignore_index=True)


def phase_runs(arm, phase):
    if phase == 'train':
        return [EARLY[arm], MIDDLE[arm]]
    return [FINAL[arm]]


def export(arm, phase, device):
    if phase == 'test':
        assert all((OUT / candidate / 'report/validation_lock.json').exists() for candidate in ARMS)
    anchors = pd.read_csv(OUT / 'anchor_keys.csv', parse_dates=['date'])
    runs = phase_runs(arm, phase)
    cfg = cfg_for(runs[0])
    directory = Path(cfg['cache_path']).parent if phase == 'train' else STANDARD / 'snapshots' / (
        'validation' if phase == 'validation' else 'history')
    identity = dict(models=[model_identity(run) for run in runs],
                    anchor_keys_sha256=sha256(OUT / 'anchor_keys.csv'),
                    snapshot_sha256=sha256(directory / 'manifest.json'),
                    oof_source_sha256=sha256(SOURCE), source_sha256=sha256(Path(__file__)),
                    representation='128 cosine similarities to fixed pre-2010 input anchors')
    target = OUT / arm / 'vectors' / f'{phase}.parquet'
    manifest = target.with_suffix('.json')
    if target.exists():
        old = json.loads(manifest.read_text())
        assert all(old[k] == v for k, v in identity.items())
        assert old['output_sha256'] == sha256(target)
        return
    if phase == 'train':
        source = pd.read_parquet(SOURCE)
        days = pd.DatetimeIndex(sorted(source.date.unique()))
        assert len(days) == 410
        assert pd.to_datetime(source.decision_at, utc=True).ge(pd.Timestamp('2010-01-01', tz='UTC')).all()
        folds = [(runs[0], days[days < '2014-01-01']), (runs[1], days[days >= '2014-01-01'])]
    else:
        _, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                      TAPE.with_name('eligibility.parquet'), phase=phase)
        days = pd.DatetimeIndex(schedule.date)
        folds = [(runs[0], days)]
    output = []
    for run, fold_days in folds:
        cutoff = pd.Timestamp(cfg_for(run)['fit_cutoff']).tz_localize(None)
        assert len(fold_days) and (fold_days >= cutoff).all()
        prefix = OUT / arm / 'anchor_vectors' / ('train_' + str(cutoff.year) if phase == 'train' else 'final2018')
        frame = project_run(run, directory, fold_days, anchors, device, prefix)
        output.append(frame)
    result = pd.concat(output, ignore_index=True)
    assert not result.duplicated(['date', 'symbol']).any()
    assert np.isfinite(result[[f'z{k}' for k in range(128)]].to_numpy()).all()
    assert result.date.nunique() == {'train': 410, 'validation': 153, 'test': 297}[phase]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial.parquet')
    result.to_parquet(temporary, index=False)
    temporary.replace(target)
    write(manifest, dict(**identity, rows=len(result), weeks=result.date.nunique(), output_sha256=sha256(target)))
    diagnostics(arm)


def diagnostics(arm):
    folder = OUT / arm / 'anchor_vectors'
    files = sorted(folder.glob('*.npy'))
    if not files:
        return
    gram = {path.stem: np.load(path) @ np.load(path).T for path in files}
    baseline = gram.get('train_2010')
    if baseline is not None:
        write(OUT / arm / 'alignment_diagnostics.json', dict(
            description='Anchor Gram drift is descriptive and is not used for model selection',
            gram_rmse_to_2010={name: float(np.sqrt(np.mean((value - baseline) ** 2)))
                               for name, value in gram.items()}))


def self_check():
    rng = np.random.default_rng(42)
    z, anchor = rng.normal(size=(17, 128)), rng.normal(size=(128, 128))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    anchor /= np.linalg.norm(anchor, axis=1, keepdims=True)
    rotation, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    np.testing.assert_allclose(z @ anchor.T, (z @ rotation) @ (anchor @ rotation).T, atol=1e-12)
    for arm in ARMS:
        assert pd.Timestamp(cfg_for(EARLY[arm])['fit_cutoff']).year == 2010
        assert pd.Timestamp(cfg_for(FINAL[arm])['fit_cutoff']).year == 2018
    print('self-check passed: common-anchor rotation invariance and encoder cutoffs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare', action='store_true')
    actions.add_argument('--export-test', choices=ARMS)
    actions.add_argument('--self-check', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.self_check:
        self_check()
    else:
        device = torch.device(args.device)
        with gpu_lock(device):
            if args.prepare:
                anchor_keys()
                for arm in ARMS:
                    prepare_encoder(arm, device)
                    for phase in ('train', 'validation'):
                        export(arm, phase, device)
            else:
                export(args.export_test, 'test', device)
