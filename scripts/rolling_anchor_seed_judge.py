"""Seed-specific version of the frozen rolling-anchor judge training protocol."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch


def load(arm, device, seed, rr):
    report = rr.OUT / arm / 'report'
    lock = json.loads((report / 'validation_lock.json').read_text(encoding='utf-8'))
    assert lock['seed'] == seed
    return rr.load_heads(report, device)


def fit(arm, device, seed, rr):
    report = rr.OUT / arm / 'report'
    report.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path(rr.__file__),
             rr.ROOT / 'scripts/prepare_rolling_anchor_vectors.py',
             rr.ROOT / 'scripts/replay_pair_backbone_rerank.py',
             rr.ROOT / 'scripts/replay_vector_pair_full.py',
             rr.SOURCE, rr.OUT / 'anchor_keys.csv']
    paths += [rr.vector_path(arm, phase) for phase in ('train', 'validation')]
    paths += [rr.vector_path(arm, phase).with_suffix('.json') for phase in ('train', 'validation')]
    identity = dict(seed=seed, files={str(p): rr.sha256(p) for p in paths})
    manifest = report / 'input_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8')) == identity
    else:
        rr.write(manifest, identity)
    if (report / 'validation_lock.json').exists():
        assert json.loads((report / 'validation_lock.json').read_text(encoding='utf-8'))['input_hashes'] == identity
        return load(arm, device, seed, rr)
    vectors = rr.read_vectors(arm, 'train')
    raw = pd.read_parquet(rr.SOURCE)
    raw.date = pd.to_datetime(raw.date)
    raw = raw.merge(vectors, on=['date', 'symbol'], validate='one_to_one')
    assert len(raw) == len(vectors) and raw.date.nunique() == 410
    validation, schedule = rr.source(arm, 'validation')
    selected, choices, trace = {}, [], []
    for side, sign in [('long', 1), ('short', -1)]:
        rows = []
        for day, frame in raw.groupby('date', sort=True):
            assert day < pd.Timestamp('2018-01-01')
            frame = rr.pool(frame, side)
            returns = sign * frame[side + '_r'].to_numpy()
            mature = pd.to_datetime(frame.label_available_at, utc=True).lt(
                pd.Timestamp('2018-01-01', tz='Asia/Shanghai'))
            returns[~mature] = np.nan
            if np.isfinite(returns).sum() >= 2:
                rows.append((torch.tensor(frame[rr.Z].to_numpy(), dtype=torch.float32),
                             torch.tensor(returns, dtype=torch.float32)))
        assert len(rows) == 408
        torch.manual_seed(seed)
        model = rr.Judge().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        best, best_state, best_epoch = -np.inf, None, None
        start_epoch, history = 0, []
        state_path = report / (side + '_training_state.pt')
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=True)
            assert state['seed'] == seed and state['input_hashes'] == identity
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'].cpu())
            if device.type == 'cuda':
                torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
            start_epoch, best, best_epoch = state['epoch'], state['best'], state['best_epoch']
            best_state, history = state['best_state'], state['history']
        for epoch in range(start_epoch + 1, 13):
            started = time.monotonic()
            losses = []
            for index, ix in enumerate(torch.randperm(len(rows)).tolist()):
                losses.append(rr.train_step(model, optimizer, *rows[ix]))
                if index % 100 == 0:
                    print('training', seed, arm, side, epoch, index, len(rows), flush=True)
            assert all(value is not None and np.isfinite(value) for value in losses)
            model.eval()
            book = 'L20' if side == 'long' else 'S10'
            ledger, _ = rr.run_book(rr.selected_frame(validation, model, side), schedule,
                                    rr.BOOKS[book], 10, .0835)
            sharpe = rr.yearly_stats(ledger)['sharpe']
            history.append(dict(seed=seed, arm=arm, side=side, epoch=epoch, train_weeks=len(rows),
                                loss=float(np.mean(losses)), validation_sharpe=sharpe))
            if sharpe > best:
                best, best_epoch, best_state = sharpe, epoch, copy.deepcopy(model.state_dict())
            temporary = state_path.with_suffix('.tmp')
            torch.save(dict(seed=seed, input_hashes=identity, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), epoch=epoch, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                            best=best, best_epoch=best_epoch, best_state=best_state, history=history), temporary)
            temporary.replace(state_path)
            pd.DataFrame(history).to_csv(report / (side + '_training.csv'), index=False)
            print(seed, arm, side, epoch, 'validation Sharpe', sharpe,
                  'seconds', round(time.monotonic() - started, 2), flush=True)
        model.load_state_dict(best_state)
        selected[side] = model.eval()
        choices.append(dict(side=side, epoch=best_epoch, validation_sharpe=best))
        trace.extend(history)
    temporary = report / 'heads.tmp'
    torch.save({side: model.state_dict() for side, model in selected.items()}, temporary)
    temporary.replace(report / 'heads.pt')
    rr.write(report / 'validation_lock.json', dict(seed=seed, selections=choices, input_hashes=identity,
             heads_sha256=rr.sha256(report / 'heads.pt'),
             selection='full validation net Sharpe, same head for full and Swiss6'))
    pd.DataFrame(trace).to_csv(report / 'training.csv', index=False)
    return selected


def self_check(rr):
    """Exercise the same seed and optimizer/RNG continuation used by fit, on CPU."""
    torch.manual_seed(43)
    initial = rr.Judge()
    torch.manual_seed(43)
    repeated = rr.Judge()
    assert all(torch.equal(a, b) for a, b in zip(initial.parameters(), repeated.parameters()))
    torch.manual_seed(44)
    different = rr.Judge()
    assert any(not torch.equal(a, b) for a, b in zip(initial.parameters(), different.parameters()))
    torch.manual_seed(0)
    rows = [(torch.randn(7, 128), torch.randn(7)) for _ in range(3)]
    model = copy.deepcopy(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    for ix in torch.randperm(len(rows)).tolist():
        rr.train_step(model, optimizer, *rows[ix])
    state = copy.deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()))
    order = torch.randperm(len(rows)).tolist()
    for ix in order:
        rr.train_step(model, optimizer, *rows[ix])
    resumed = rr.Judge()
    resumed.load_state_dict(state['model'])
    other_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.001, weight_decay=.01)
    other_optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    resumed_order = torch.randperm(len(rows)).tolist()
    assert resumed_order == order
    for ix in resumed_order:
        rr.train_step(resumed, other_optimizer, *rows[ix])
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters()))
    print('seed judge self-check passed: seed identity and exact optimizer/RNG continuation', flush=True)
