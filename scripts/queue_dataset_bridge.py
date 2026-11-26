"""Freeze dataset bridge jobs; exploratory runs explicitly retain Q1 limitations."""
import argparse
from datetime import datetime
import hashlib
import json
import importlib.metadata
from pathlib import Path
import shutil
import sys

import pandas as pd
import yaml

from build_dataset_snapshot import TZ, sha256
from weekly_followup_queue import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
ARM_PRIORITY = {'B0': 10, 'CS': 20, 'D2': 30, 'A1': 40,
                'CB': 50, 'CB_SELF': 51, 'ADN': 52, 'ADN_SELF': 53}


def freeze_source(batch):
    paths = sorted((ROOT / 'src/quant_mvp').glob('*.py')) + [
        ROOT / 'scripts/run_weekly_architecture.py', ROOT / 'scripts/r1111_common.py',
    ]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    target = batch / 'source' / digest[:16]
    if not target.exists():
        stage = target.with_name(target.name + '.partial')
        stage.mkdir(parents=True)
        for p in paths:
            out = stage / p.relative_to(ROOT)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)
        stage.rename(target)
    if any(sha256(target / name) != h for name, h in hashes.items()):
        raise ValueError('frozen code differs from the registered source')
    return target, digest, {str(target / name): h for name, h in hashes.items()}


def gate_names_for(smoke_batches, exploratory):
    if exploratory and smoke_batches is not None:
        raise ValueError('exploratory runs must use the full training budget')
    if smoke_batches is not None:
        return []
    return ['G_BRIDGE'] if exploratory else ['G_CAUSAL', 'G_LEDGER', 'G_BRIDGE']


def enqueue(batch, snapshot, arm, seed, attempt, smoke_batches=None, exploratory=False):
    if arm not in ARM_PRIORITY:
        raise ValueError('unknown dataset experiment arm')
    gate_names = gate_names_for(smoke_batches, exploratory)
    if (batch / 'queue/closed').exists():
        raise ValueError('queue is closed')
    manifest_path = snapshot / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source, source_hash, files = freeze_source(batch)
    calendar = pd.read_parquet(snapshot / 'sessions.parquet', columns=['date'])
    dates = pd.DatetimeIndex(calendar.date)
    fit_at = pd.Timestamp('2018-01-01', tz=TZ)
    select_at = pd.Timestamp('2020-01-01', tz=TZ)
    if dates.max() >= select_at.tz_localize(None):
        raise ValueError('development snapshot extends into the outer year')
    parent = ROOT / 'outputs/weekly_architecture_v1/runs' / f'{"CS" if arm == "CS" else "B0"}_s42/config.yaml'
    base = yaml.safe_load(parent.read_text(encoding='utf-8'))
    cfg = dict(base, dataset_schema_version=2, provider='local_sina_history_bridge_Q1',
               n_days=len(dates), n_stocks=manifest['n_stocks'],
               snapshot_manifest=str(manifest_path), source_sha256=source_hash,
               cache_path=str(snapshot/'weekly.parquet'), labels_path=str(snapshot/'labels.parquet'),
               universe_path=str(snapshot/'universe.csv'), market_path=str(snapshot/'market_features.csv'),
               train_end=int(dates.searchsorted(fit_at.tz_localize(None))), valid_end=len(dates),
               fit_cutoff=fit_at.isoformat(), selection_at=select_at.isoformat(),
               outer_start=select_at.isoformat(), outer_end=pd.Timestamp('2021-01-01', tz=TZ).isoformat(),
               save_epoch_scores=False, save_epoch_checkpoints=True, seed=seed)
    if list(cfg['feature_names']) != manifest['features']:
        raise ValueError('snapshot feature order differs from the parent')
    if 'industry_ids.parquet' in manifest['files']:
        cfg.update(industry_ids_path=str(snapshot/'industry_ids.parquet'),
                   unknown_industry_id=manifest['unknown_industry_id'],
                   industry_classification='Shenwan dated vendor diagnostic; missing IDs are unknown')
    if arm == 'D2':
        cfg['normalization'] = 'robust_mad'
    if arm in ('CB', 'CB_SELF', 'ADN', 'ADN_SELF'):
        cfg.update(conditional_score='bilinear' if arm.startswith('CB') else 'adaln',
                   conditional_context='self' if arm.endswith('_SELF') else 'cross',
                   conditional_rank=8)
    if arm == 'A1':
        cfg.update(augmentation='mask_past_groups', augmentation_groups=[
            ['ret1', 'ret2', 'ret5', 'ret10', 'ret20', 'ret60', 'mom5', 'mom20', 'mom60', 'oc'],
            ['vlog', 'vchg', 'volume_z5', 'volume_z20', 'volume_z60', 'amount_z20'],
            ['vol5', 'vol20', 'vol60', 'hl', 'close_pos', 'range5', 'range20', 'range60'],
            ['d_on', 'd_in', 'dfront', 'd_onn', 'd_back', 'd_mon'],
        ])
    if smoke_batches is not None:
        cfg.update(epochs=1, smoke_batches=smoke_batches)
    cfg.update(evidence_scope='Q1 exploratory' if exploratory else 'gated research',
               eligible_for_promotion=not exploratory)
    name = f'{"research_" if exploratory else "smoke_" if smoke_batches is not None else ""}{arm}_F0_s{seed}_a{attempt}'
    run = batch / 'runs' / name
    config = batch / 'configs' / (name + '.yaml')
    inbox = batch / 'queue/inbox' / (name + '.json')
    if any(p.exists() for p in (run, config, inbox)):
        raise FileExistsError(name)
    for path in (config.parent, inbox.parent, batch/'registry'):
        path.mkdir(parents=True, exist_ok=True)
    base_path = batch/'base_dev.yaml'
    if not base_path.exists():
        base_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding='utf-8')
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    files.update({str(snapshot / f): h for f, h in manifest['files'].items()})
    files.update({str(config): sha256(config), str(manifest_path): sha256(manifest_path),
                  str(base_path): sha256(base_path)})
    gates = {f'gates/{name}.json': {} for name in gate_names}
    if gate_names:
        if not exploratory:
            gates['gates/G_CAUSAL.json'] = {'snapshot_id': manifest['snapshot_id']}
        gates['gates/G_BRIDGE.json'] = {'snapshot_id': manifest['snapshot_id']}
    hash_manifest = f'registry/{name}_inputs.json'
    atomic_write_json(batch/hash_manifest, {
        'files': files, 'gates': gates, 'python': sys.version,
        'versions': {pkg: importlib.metadata.version(pkg)
                     for pkg in ('torch', 'numpy', 'pandas', 'pyarrow')},
    })
    common = ['--root', str(batch), '--dev-data', str(snapshot), '--device', 'cuda',
              '--cfg', str(config), '--run', str(run)]
    command = [sys.executable, '-u', 'scripts/run_weekly_architecture.py']
    atomic_write_json(inbox, dict(
        id=name, cwd=str(source), hash_manifest=hash_manifest,
        evidence_scope=cfg['evidence_scope'], eligible_for_promotion=not exploratory,
        priority=ARM_PRIORITY[arm],
        needs=list(gates), submitted_at=datetime.now().astimezone().isoformat(),
        cfg_sha256=files[str(config)], data_sha256=files[str(manifest_path)],
        commands=[command+['train']+common, command+['scores']+common],
        outputs=[f'runs/{name}/dev_scores.parquet', f'runs/{name}/epoch_{cfg["epochs"]}.pt'],
    ))
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--arm', choices=tuple(ARM_PRIORITY), default='B0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--smoke-batches', type=int)
    parser.add_argument('--exploratory', action='store_true',
                        help='full Q1 hypothesis training; no promotion or verified return claims')
    args = parser.parse_args()
    if args.smoke_batches is not None and not 1 <= args.smoke_batches <= 20:
        parser.error('--smoke-batches must be between 1 and 20')
    print(enqueue(args.root.resolve(), args.snapshot.resolve(), args.arm, args.seed,
                  args.attempt, args.smoke_batches, args.exploratory), flush=True)


if __name__ == '__main__':
    main()
