"""Prune the probe-selected factors into a training shortlist, using ONLY
train-window information.

Inputs: outputs/alpha360_probe/alpha360_probe.csv (selection already made by
the train-only rule).  This script recomputes the selected candidates' anchor
matrices, measures mean pairwise cross-sectional |Spearman| over TRAIN anchors
(valid set = same availability definition as the probe), then greedily admits
factors in robust-t order with a |corr| <= 0.70 bar against everything
already admitted.  Validation/test numbers are never touched here - they stay
read-only diagnostics from the probe.

Run:  python scripts/alpha360_shortlist_prune.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from alpha360_weekly_incic_probe import (BASE_FEATURES, CACHE, MIN_CS, RAW_DIR,
                                         TRAIN_END, build_candidates, load_daily)

CORR_BAR = 0.70


def main():
    probe = pd.read_csv('outputs/alpha360_probe/alpha360_probe.csv')
    sel = probe[probe.selected].sort_values('robust_t', ascending=False)
    sel = sel[sel.max_corr_base <= 0.90]          # pre-registered redundancy flag
    names = sel.factor.tolist()
    print('train-selected factors (robust-t order, redundancy flag applied):')
    print(sel[['factor', 'family', 'robust_t', 'max_corr_base']].to_string(index=False))

    weekly = pd.read_parquet(CACHE)
    symbols = sorted(weekly.symbol.unique())
    dates = pd.to_datetime(sorted(weekly.date.unique())).values
    T, N = len(dates), len(symbols)
    idx = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    al = weekly.set_index(['date', 'symbol']).reindex(idx)
    B = al[BASE_FEATURES].to_numpy(dtype='float64').reshape(T, N, len(BASE_FEATURES))
    OBS = al.observed.to_numpy().reshape(T, N).astype(bool)

    daily = load_daily(symbols)
    anchor_di = np.searchsorted(daily['close'].index.values.astype('datetime64[ns]'),
                                dates, side='right') - 1
    cands = build_candidates(daily)
    del daily
    M = np.stack([cands[k][anchor_di] for k in names], axis=2)[:TRAIN_END]  # [Ttr, N, K]
    Btr, Otr = B[:TRAIN_END], OBS[:TRAIN_END]
    K = len(names)

    corr_sum = np.zeros((K, K))
    n_dates = 0
    for t in range(TRAIN_END):
        valid = Otr[t] & np.isfinite(Btr[t]).all(axis=1) & np.isfinite(M[t]).all(axis=1)
        if valid.sum() < MIN_CS:
            continue
        R = np.apply_along_axis(lambda a: pd.Series(a).rank().to_numpy(), 0, M[t][valid])
        R = R - R.mean(0)
        ss = np.sqrt((R * R).sum(0))
        corr_sum += np.abs((R.T @ R) / np.maximum(np.outer(ss, ss), 1e-18))
        n_dates += 1
    corr = corr_sum / n_dates
    print(f'\nmean pairwise |rank corr| over {n_dates} train anchors')

    admitted, order = [], []
    for j, k in enumerate(names):
        worst = max((abs(corr[j, i]) for i in admitted), default=0.0)
        if worst <= CORR_BAR:
            admitted.append(j)
            order.append(k)
            print(f'  ADMIT  {k:<14} max corr vs admitted {worst:.3f}')
        else:
            print(f'  drop   {k:<14} corr {worst:.3f} vs {{'
                  + ', '.join(names[i] for i in admitted if abs(corr[j, i]) == worst) + '}')
    out = sel.set_index('factor').loc[order].reset_index()
    out.to_csv('outputs/alpha360_probe/shortlist.csv', index=False)
    print(f'\nshortlist ({len(order)}): {", ".join(order)}')
    print('OOS diagnostics stay read-only; step-2 training adjudicates with pre-registered criteria.')


if __name__ == '__main__':
    main()
