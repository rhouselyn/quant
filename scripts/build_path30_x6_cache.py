"""Build the monopen_x6 cache: a copy of the 2004 Friday path30 cache with six
probe-selected daily-path factors appended.

Base:   data/sw_580_observed_features_2004_fri_path30  (30 features, W-FRI)
Output: data/sw_580_observed_features_2004_fri_path30_x6 (same rows + 6 cols)

The six factors come verbatim from the zero-training probe
(``scripts/alpha360_weekly_incic_probe.py`` -> ``outputs/alpha360_probe``):
rangepos60, ivol60, klow20, max40, vov20, hi20.  They are recomputed here from
the same raw daily panel with the same ``build_candidates`` code and sampled at
the Friday calendar anchors (last daily bar <= Friday, i.e. suspended names
carry their last observed value); calendar rows where the whole market was
closed are forward-filled like the cache's own closed-week convention.  Only
the six columns are new - target, observed, execution fields and the existing
30 features are bit-identical to the base cache.

Also prints an informational incIC check of the six on THIS panel's train
window (the selection itself was made on the Monday panel; this is a sign
sanity check, not a re-selection).

Run:  python scripts/build_path30_x6_cache.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from alpha360_weekly_incic_probe import (BASE_FEATURES, NW_LAG, RAW_DIR,
                                         build_candidates, load_daily)

SRC = Path('data/sw_580_observed_features_2004_fri_path30')
OUT = Path('data/sw_580_observed_features_2004_fri_path30_x6')
SIX = ['rangepos60', 'ivol60', 'klow20', 'max40', 'vov20', 'hi20']
TRAIN_END, VALID_END = 731, 888
MIN_CS = 300


def nw_t(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype='float64')
    T = len(x)
    if T < 30:
        return np.nan
    mu = float(x.mean())
    x = x - mu
    g = [float(x @ x) / T]
    for k in range(1, NW_LAG + 1):
        g.append(float(x[k:] @ x[:-k]) / T)
    var = g[0] + 2 * sum((1 - k / (NW_LAG + 1)) * g[k] for k in range(1, NW_LAG + 1))
    return mu / np.sqrt(max(var, 1e-18) / T)


def main():
    assert not (OUT / 'weekly.parquet').exists(), f'{OUT} already exists'
    OUT.mkdir(parents=True)
    weekly = pd.read_parquet(SRC / 'weekly.parquet')
    symbols = sorted(weekly.symbol.unique())
    dates = pd.to_datetime(sorted(weekly.date.unique())).values
    T, N = len(dates), len(symbols)
    idx = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    al = weekly.set_index(['date', 'symbol']).reindex(idx)
    B = al[BASE_FEATURES].to_numpy(dtype='float64').reshape(T, N, len(BASE_FEATURES))
    Y = al.target.to_numpy(dtype='float64').reshape(T, N)
    OBS = al.observed.to_numpy().reshape(T, N).astype(bool)
    WCLOSE = al.close.to_numpy(dtype='float64').reshape(T, N)

    daily = load_daily(symbols)
    dd = daily['close'].index.values.astype('datetime64[ns]')
    anchor_di = np.searchsorted(dd, dates, side='right') - 1
    assert (anchor_di >= 0).all()
    dc = daily['close'].to_numpy()
    sel = OBS & np.isfinite(WCLOSE) & np.isfinite(dc[anchor_di])
    diff = np.abs(WCLOSE[sel] / dc[anchor_di][sel] - 1)
    print(f'anchor close alignment: median {np.median(diff):.2e}, '
          f'p99.9 {np.quantile(diff, 0.999):.2e} over {sel.sum()} cells')
    assert np.quantile(diff, 0.999) < 1e-4

    print('computing the six factors ...')
    cands = build_candidates(daily)
    del daily
    M = np.stack([cands[k][anchor_di] for k in SIX], axis=1)   # [T, N, 6]
    del cands
    # Closed-market rows (no observed stock that week) carry the previous
    # week's values, matching the cache's closed-week ffill convention.
    closed = ~OBS.any(axis=1)
    for t in range(T):
        if closed[t] and t:
            M[t, np.isnan(M[t]).all(axis=1)] = M[t - 1][np.isnan(M[t]).all(axis=1)]

    # informational incIC of the six on this Friday panel's train window
    ic = {k: [] for k in SIX}
    for t in range(TRAIN_END):
        base_ok = np.isfinite(B[t]).all(axis=1)
        for j, k in enumerate(SIX):
            valid = OBS[t] & np.isfinite(Y[t]) & base_ok & np.isfinite(M[t, j])
            vi = np.where(valid)[0]
            if len(vi) < MIN_CS:
                continue
            rank = lambda a: pd.Series(a).rank().to_numpy()
            X = np.column_stack([np.ones(len(vi)), np.apply_along_axis(rank, 0, B[t][vi])])
            Z = np.column_stack([rank(Y[t][vi]), rank(M[t, j][vi])])
            R = Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]
            zy, zc = R[:, 0], R[:, 1]
            ic[k].append(float(zy @ zc) / max(float(np.sqrt((zy @ zy) * (zc @ zc))), 1e-18))
    print('\ninformational incIC on the FRIDAY train window (selection was Monday-panel):')
    for k in SIX:
        s = np.array(ic[k])
        print(f'  {k:<12} incIC {np.nanmean(s):+.4f}  NW t {nw_t(s):+.2f}  ({np.isfinite(s).sum()} anchors)')

    for j, k in enumerate(SIX):
        weekly[k] = M[:, j].reshape(-1)
    weekly.to_parquet(OUT / 'weekly.parquet', index=False)
    for f in ['universe.csv', 'market_features.csv']:
        shutil.copy(SRC / f, OUT / f)
    print(f'\nwrote {OUT / "weekly.parquet"}: {len(weekly)} rows, '
          f'{weekly.shape[1]} cols; new cols finite on observed cells: '
          f'{ {k: float(np.isfinite(weekly[k][weekly.observed]).mean()) for k in SIX} }')


if __name__ == '__main__':
    main()
