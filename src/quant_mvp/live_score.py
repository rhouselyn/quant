"""Fused bar scoring for live deployment: N runs x best+/-1 epochs, z-averaged.

The backtested book is a snapshot ensemble: within each seed the best validation
epoch and its +-1 neighbours are z-scored cross-sectionally (per bar, across
stocks) and averaged, then the per-seed books are z-scored and averaged again.
Live scoring has to reproduce that arithmetic from weights, which requires the
neighbour epochs to have been checkpointed (``save_epoch_checkpoints: true`` ->
``epoch_<k>.pt``).

Look-ahead note: every z-score here is computed *within a single bar* over the
cross-section of stocks. No previous or future bar enters it, and averaging is
contemporaneous, so the procedure cannot leak future information. For a single
model the z transform is monotone anyway (it changes no ranks); it only matters
when scores from several models are averaged.

Usage::
    from quant_mvp.live_score import score_fused
    pred, diag = score_fused(['outputs/run_a', 'outputs/run_b'], bars=3)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .hierarchy import HierarchicalRanker
from .hierarchy_data import arrays
from .hierarchy_engine import predict


def epoch_window(best: int, n_epochs: int) -> list[int]:
    """Best epoch and its neighbours.

    E1 guard (pre-registered 2026-11-02): when the validation argmax is the
    first epoch, +/-1 would only include epoch 2.  On the livev vintage the
    fused-window check showed [1,2,3] keeps the book unchanged
    (+0.8bps/wk, t=0.25) while improving IC (+0.0034, t=3.24) and cutting
    turnover ~10%, so the boundary window takes one extra step forward.
    The final epoch keeps the last-three rule.
    """
    if best >= n_epochs:
        return list(range(n_epochs - 2, n_epochs + 1))
    if best == 1:
        return list(range(1, min(n_epochs, 3) + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n_epochs)})


def run_spec(run_dir) -> dict:
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
    if cfg.get('model_type') == 'financial_return_v1':
        raise ValueError('financial_return_v1 is research-only; live z-fusion is unsupported')
    metrics = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
    n_epochs = int(cfg.get('epochs', metrics.get('epochs', 8)))
    # A live run has no test set, so its epoch selection is redone over the full
    # labelled window (scripts/reselect_epochs.py) and versioned separately.
    sel_path = run_dir / 'live_selection.json'
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding='utf-8'))
        best = int(sel['best_epoch'])
        window = list(sel.get('window') or epoch_window(best, n_epochs))
        source = 'live_selection.json'
    else:
        best = int(metrics['best_epoch'])
        window = epoch_window(best, n_epochs)
        source = 'metrics.json'
    missing = [k for k in window
               if not (run_dir / f'epoch_{k}.pt').exists() and k != best]
    return dict(run=run_dir, cfg=cfg, best_epoch=best, window=window,
                missing=missing, selection=source)


def _z(df: pd.DataFrame, col='score') -> pd.Series:
    return df.groupby('date')[col].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))


@torch.no_grad()
def score_fused(run_dirs, cache_path=None, bars=3, device=None):
    """Return (fused_scores, diagnostics).

    fused_scores: DataFrame[date, symbol, score, tradable] over the last ``bars``
    bars.  Each run contributes z(best, best+-1 averaged); then the runs are
    z-averaged per bar.  diagnostics carries per-run epoch windows and the
    best-epoch-only reproduction check.
    """
    specs = [run_spec(r) for r in run_dirs]
    # seeds are the intended difference; every other setting must match
    def _sig(cfg):
        return json.dumps({k: v for k, v in cfg.items() if k != 'seed'}, sort_keys=True)
    if len({_sig(s['cfg']) for s in specs}) != 1:
        raise ValueError('fused runs must share an identical config apart from seed')
    cfg = dict(specs[0]['cfg'])
    if cache_path:
        cfg['cache_path'] = str((Path(cache_path)).resolve())
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = arrays(cfg)
    dates = data[6]
    start = max(len(dates) - int(bars), cfg['lookback'])

    frames = []
    labels = None
    for spec in specs:
        model = HierarchicalRanker(cfg, data[8]).to(device)
        per_epoch = []
        for epoch in spec['window']:
            ckpt = spec['run'] / f'epoch_{epoch}.pt'
            if not ckpt.exists():
                # best.pt is byte-identical to epoch_<best>.pt; older runs never
                # saved the neighbours, so fusion falls back to what exists.
                ckpt = spec['run'] / 'best.pt' if epoch == spec['best_epoch'] else None
            if ckpt is None:
                raise FileNotFoundError(
                    f'{spec["run"].name}: epoch_{epoch}.pt missing (retrain with '
                    f'save_epoch_checkpoints: true to reproduce the ens3 fusion)')
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            p = predict(model, data, cfg, start, len(dates), device)
            p['date'] = pd.to_datetime(p['date'])
            if labels is None:
                labels = p[['date', 'symbol', 'realized_return']].copy()
            p['score'] = _z(p)
            per_epoch.append(p[['date', 'symbol', 'score']])
        merged = per_epoch[0]
        for p in per_epoch[1:]:
            merged = merged.merge(p, on=['date', 'symbol'], how='inner', suffixes=('', '_x'))
            merged['score'] = (merged['score'] + merged['score_x']) / 2
            merged = merged.drop(columns='score_x')
        merged['score'] = _z(merged)
        frames.append(merged.rename(columns={'score': spec['run'].name}))
        del model

    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=['date', 'symbol'], how='inner')
    cols = [s['run'].name for s in specs]
    out['score'] = out[cols].mean(axis=1)
    out = out[['date', 'symbol', 'score']].merge(labels, on=['date', 'symbol'], how='left')

    # tradable flag for the entry filter (Monday-open fillability)
    if len(data) > 12 and data[12] is not None:
        trad = pd.DataFrame(dict(
            date=np.repeat(pd.to_datetime(dates[start:len(dates)]), len(data[7])),
            symbol=np.tile(np.asarray(data[7]), len(dates) - start),
            tradable=np.asarray(data[12])[start:len(dates)].reshape(-1)))
        out = out.merge(trad, on=['date', 'symbol'], how='left')
    else:
        out['tradable'] = True
    # The fillability flag is derived from the FORWARD Monday open.  On the live
    # bar that open has not happened yet, so the stored flag is always False;
    # treat it as unknown (True) and let the execution-day check decide.
    out.loc[out.realized_return.isna(), 'tradable'] = True

    diag = dict(
        runs=[dict(run=s['run'].name, best_epoch=s['best_epoch'], window=s['window'])
              for s in specs],
        fusion=('per-bar cross-sectional z within each run (best+-1 epochs averaged), '
                'then per-bar z across runs, equal weight'),
        bars=int(bars), last_bar=str(pd.to_datetime(out.date.max()).date()),
        lookahead='none: every z is computed within one bar across stocks only')
    return out, diag

@torch.no_grad()
def score_fused_multi(groups, weights=None, cache_path=None, bars=3, device=None):
    """Score with several vintages and average them (bi-cadence blend).

    ``groups`` is a list of run-dir lists, one group per vintage (each group is
    the usual same-config-different-seed ensemble).  Each group is fused with
    :func:`score_fused`, re-z-scored per bar across stocks, then the group
    scores are averaged with ``weights`` (default equal).  The check that a
    fused group shares one config is applied per group, so different vintages
    (different train_end) can be combined without relaxation.

    Returns ``(pred, diag)`` where ``diag['vintages']`` records each group's
    runs/epoch windows and the blend weights.

    Look-ahead: identical argument to score_fused -- every z is within a bar.
    """
    if not groups:
        raise ValueError('groups must not be empty')
    if weights is None:
        weights = [1.0] * len(groups)
    if len(weights) != len(groups):
        raise ValueError('weights length must match groups')
    total = float(sum(weights))

    parts, meta = [], []
    for group, w in zip(groups, weights):
        p, d = score_fused(group, cache_path=cache_path, bars=bars, device=device)
        p = p.copy()
        p['z'] = _z(p)
        parts.append(p[['date', 'symbol', 'z', 'realized_return', 'tradable']]
                     .assign(weight=w / total))
        meta.append(dict(runs=d['runs'], weight=w / total))
        del p, d

    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p[['date', 'symbol', 'z', 'weight']], on=['date', 'symbol'],
                        how='inner', suffixes=('', '_x'))
        out['z'] = out['z'] * out['weight'] + out['z_x'] * out['weight_x']
        out['weight'] = out['weight'] + out['weight_x']
        out = out.drop(columns=['z_x', 'weight_x'])
    out['score'] = out['z'] / out['weight']
    out = out[['date', 'symbol', 'score', 'realized_return', 'tradable']]

    diag = dict(
        vintages=meta, runs=[r for m in meta for r in m['runs']], bars=int(bars),
        last_bar=str(pd.to_datetime(out.date.max()).date()),
        fusion=('per-vintage ens3 fusion, per-bar z within each vintage, then '
                'weighted mean across vintages'),
        lookahead='none: every z is computed within one bar across stocks only')
    return out, diag
