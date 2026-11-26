"""Score restored three-year validation or locked subsequent history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.financial_return import build_model, is_financial, score_columns, distribution_metadata
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy_engine import predict
from quant_mvp.training_state import require_committed_epochs
from run_weekly_architecture import verified_snapshot
from r1111_common import sha256

CUTOFF = pd.Timestamp('2021-01-08')


def verify_committed_preprocessing(run, cfg, preprocessing):
    """Bind new score inputs to the committed training state."""
    path = run/'training_state.pt'
    if not path.is_file():
        raise ValueError('scoring requires a committed training state')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if json.loads(state['config_json']) != cfg:
        raise ValueError('scoring config differs from committed state')
    digest = hashlib.sha256(json.dumps(preprocessing, sort_keys=True, default=str).encode('utf-8')).hexdigest()
    if state['identity']['data'][9] != digest:
        raise ValueError('scoring preprocessing differs from committed state')


def financial_run_identity(run, cfg, preprocessing):
    verify_committed_preprocessing(run, cfg, preprocessing)
    expected = distribution_metadata(cfg, preprocessing)
    if json.loads((run/'distribution.json').read_text(encoding='utf-8')) != expected:
        raise ValueError('financial distribution metadata changed')
    return expected


def verify_financial_scores(path, run, cfg, epochs):
    """Bind exported densities to the checkpoints and preprocessing selected later."""
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    preprocessing = json.loads((run/'preprocessing.json').read_text(encoding='utf-8'))
    expected = dict(distribution_metadata(cfg,preprocessing), scores_sha256=sha256(path),
                    config_sha256=sha256(run/'config.yaml'),
                    preprocessing_sha256=sha256(run/'preprocessing.json'), epochs=epochs,
                    checkpoint_sha256={str(e):sha256(run/f'epoch_{e}.pt') for e in epochs})
    if any(metadata.get(k) != v for k,v in expected.items()):
        raise ValueError('financial score manifest differs from committed members/units')


def members(run, cfg, lock_path):
    require_committed_epochs(run, range(1, cfg['epochs'] + 1))
    if lock_path is None:
        return list(range(1, cfg['epochs'] + 1))
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if (lock['config_sha256'] != sha256(run/'config.yaml')
            or lock['preprocessing_sha256'] != sha256(run/'preprocessing.json')):
        raise ValueError('selection lock input mismatch')
    epochs = lock['epochs']
    if not epochs or epochs != sorted(set(epochs)) or not all(1 <= e <= cfg['epochs'] for e in epochs):
        raise ValueError('invalid locked epochs')
    for e in epochs:
        if lock['checkpoint_sha256'][str(e)] != sha256(run/f'epoch_{e}.pt'):
            raise ValueError('checkpoint changed since validation selection')
    return epochs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validation', 'test'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--reuse-audit', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if (args.stage == 'test') != (args.lock is not None):
        parser.error('test requires a validation selection lock; validation cannot use one')
    manifest = verified_snapshot(args.snapshot/'manifest.json')
    cfg = yaml.safe_load((args.run/'config.yaml').read_text(encoding='utf-8'))
    preprocessing = json.loads((args.run/'preprocessing.json').read_text(encoding='utf-8'))
    probability = {}
    if is_financial(cfg):
        probability = financial_run_identity(args.run, cfg, preprocessing)
    elif cfg.get('daily_weekly_blocks') or (args.reuse_audit is None and (args.run/'config.initial.yaml').is_file()):
        verify_committed_preprocessing(args.run, cfg, preprocessing)
    else:
        if args.reuse_audit is None:
            raise ValueError('legacy checkpoint scoring requires --reuse-audit')
        audit = json.loads(args.reuse_audit.read_text())
        if audit.get('pass') is not True:
            raise ValueError('checkpoint reuse audit has not passed')
    epochs = members(args.run, cfg, args.lock)
    if args.stage == 'validation' and pd.Timestamp(manifest['end_exclusive']).tz_localize(None) != CUTOFF:
        raise ValueError('wrong three-year validation snapshot boundary')
    cfg = dict(cfg, cache_path=str(args.snapshot/'weekly.parquet'),
               market_path=str(args.snapshot/'market_features.csv'),
               universe_path=str(args.snapshot/'universe.csv'), scores_only=True,
               frozen_preprocessing=preprocessing)
    if cfg.get('industry_ids_path'):
        raise ValueError('this batch expects the registered static Q1 industry vocabulary')
    torch.set_num_threads(cfg.get('torch_num_threads', 4))
    data = arrays(cfg)
    dates = pd.DatetimeIndex(data[6])
    start = dates.searchsorted(pd.Timestamp('2018-01-01') if args.stage == 'validation' else CUTOFF)
    stop = dates.searchsorted(CUTOFF) if args.stage == 'validation' else len(dates)
    assert start < stop
    device = torch.device(args.device)
    model = build_model(cfg, data[8], data[9]).to(device).eval()
    frames = []
    hashes = {}
    for e in epochs:
        checkpoint = args.run/f'epoch_{e}.pt'
        hashes[str(e)] = sha256(checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
        frame = predict(model, data, cfg, start, stop, device)
        frames.append(frame[score_columns(frame)].assign(epoch=e))
        print(f'{args.run.name} {args.stage} epoch {e} scored', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.partial.parquet')
    pd.concat(frames, ignore_index=True).to_parquet(temporary, index=False)
    temporary.replace(args.out)
    args.out.with_suffix('.json').write_text(json.dumps(dict(
        stage=args.stage, snapshot_id=manifest['snapshot_id'], epochs=epochs,
        checkpoint_sha256=hashes, config_sha256=sha256(args.run/'config.yaml'),
        preprocessing_sha256=sha256(args.run/'preprocessing.json'),
        reuse_audit_sha256=sha256(args.reuse_audit) if args.reuse_audit else None,
        **probability,
        lock_sha256=sha256(args.lock) if args.lock else None,
        scores_sha256=sha256(args.out)), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
