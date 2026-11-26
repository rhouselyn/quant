"""Statistical conclusions for the weekday anchor probe (no retraining).

Reads ``tmp_cache/weekday_anchor_probe.csv`` produced by
``weekday_anchor_probe.py``: for every traded weekday a close snapshot is
taken, held exactly five trading days, and evaluated as factor RankIC plus
equal-weight top-20% / bottom-20% portfolios of the momentum composite.

This version fixes the two weaknesses of the first follow-up:

1. Windows of adjacent anchors share 4 of 5 trading days, so the naive Welch
   t-test understates the variance of anchor differences.  We use Newey-West
   (Bartlett kernel, lag 5) on the paired daily difference series instead.
2. Significance is cross-checked with a calendar-month block bootstrap, which
   is robust to heteroskedasticity and any remaining serial dependence.

Returns are log returns; portfolio columns are printed in bps per 5-day
window.  ``long_bottom20`` (long the momentum losers) is the reversal side,
which in A-shares is the historically profitable direction of this signal.

Run:  python scripts/weekday_anchor_followup.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path('tmp_cache/weekday_anchor_probe.csv')
ANCHORS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
BPS = 1e4
NW_LAG = 5
N_BOOT = 2000
SEED = 42
HALF_SPLIT = pd.Timestamp('2020-01-01')


def nw_mean_t(x):
    """Mean, Newey-West t-stat (Bartlett, lag NW_LAG) and count of a series."""
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    if n < 20:
        return np.nan, np.nan, int(n)
    mu = x.mean()
    e = x - mu
    gamma0 = (e @ e) / n
    s = gamma0
    for lag in range(1, NW_LAG + 1):
        gamma = (e[lag:] @ e[:-lag]) / n
        s += 2.0 * (1.0 - lag / (NW_LAG + 1)) * gamma
    var = s / n
    t = mu / np.sqrt(var) if var > 1e-30 else np.nan
    return mu, t, int(n)


def month_boot(diff, rng):
    """Month-block bootstrap of the mean of a paired difference series.

    Calendar months are resampled with replacement so blocks of consecutive
    (overlapping-window) observations move together.  Returns the observed
    mean, the 2.5/97.5 percentiles of the bootstrap means and a two-sided
    bootstrap p-value.
    """
    d = diff.dropna()
    months = d.index.to_period('M')
    groups = pd.Series(d.to_numpy(), index=months).groupby(level=0)
    blocks = [g.to_numpy() for _, g in groups]
    keys = np.arange(len(blocks))
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(keys, len(keys), replace=True)
        means[b] = np.concatenate([blocks[k] for k in pick]).mean()
    obs = d.mean()
    p = 2.0 * min((means <= 0).mean(), (means >= 0).mean())
    ci = np.percentile(means, [2.5, 97.5])
    return obs, ci, min(p, 1.0)


def fmt_row(name, series, scale=BPS):
    mu, t, n = nw_mean_t(series)
    ann = np.nan
    s = series.dropna()
    if s.std(ddof=1) > 0:
        ann = s.mean() / s.std(ddof=1) * np.sqrt(52)
    val = mu * scale if scale else mu
    return f'{name:<16}{val:>10.2f}{t:>8.2f}{ann:>10.3f}{n:>7d}'


def pair_diff(piv, a, b, all_dates):
    """Difference series A - B pairing each A window with the nearest B window.

    Snapshot dates of different anchors are disjoint (a calendar date is
    exactly one weekday), so pairing on snapshot dates is impossible.  Every
    traded day is some anchor's snapshot, so we map snapshot dates to trading
    day positions and pair each A window with the B window whose snapshot is
    nearest in position (distance <= 2 trading days).  Adjacent anchors then
    share 4 of 5 trading days, and the difference series is an MA-type process
    handled by the Newey-West lag and the month bootstrap.
    """
    pos = {d: i for i, d in enumerate(all_dates)}
    pa = piv[a].dropna()
    pb = piv[b].dropna()
    ia = np.array([pos[d] for d in pa.index])
    ib = np.array([pos[d] for d in pb.index])
    j = np.clip(np.searchsorted(ib, ia), 1, len(ib) - 1)
    left, right = ib[j - 1], ib[j]
    jb = np.where(np.abs(ia - left) <= np.abs(right - ia), j - 1, j)
    return pd.Series(pa.to_numpy() - pb.to_numpy()[jb], index=pa.index)


def main():
    weekly = pd.read_csv(CSV, parse_dates=['date']).set_index('date')
    # bottom-20% portfolio is top minus the spread (both are k-name means)
    weekly['long_bottom20'] = weekly['long_top20'] - weekly['long_short']
    weekly['excess_top'] = weekly['long_top20'] - weekly['market']
    weekly['excess_bottom'] = weekly['long_bottom20'] - weekly['market']

    print('=' * 78)
    print('A. per-anchor level  (log ret in bps per 5-day window; t is Newey-West lag 5)')
    print('=' * 78)
    for col, label, scale in [
            ('ic_composite', 'RankIC(momentum composite)', None),
            ('excess_top', 'excess long top20%', BPS),
            ('excess_bottom', 'excess long bottom20%', BPS),
            ('long_short', 'long-short spread', BPS),
            ('market', 'market 5d log ret', BPS)]:
        print(f'\n--- {label} ---')
        print(f'{"anchor":<16}{"mean":>10}{"NW t":>8}{"annSharpe":>10}{"n":>7}')
        for a in ANCHORS:
            s = weekly.loc[weekly['anchor'] == a, col]
            print(fmt_row(a, s, scale))

    print('\n' + '=' * 78)
    print('B. mean factor RankIC by anchor (sign matters; negative = weekly reversal)')
    print('=' * 78)
    feat_cols = [c for c in weekly.columns if c.startswith('ic_') and c != 'ic_composite']
    print(weekly.groupby('anchor')[feat_cols + ['ic_composite']].mean().round(4).to_string())

    print('\n' + '=' * 78)
    print('C. paired anchor differences (A - B): NW t and month-block bootstrap')
    print('   windows paired by nearest trading-day position (adjacent share 4/5 days)')
    print('=' * 78)
    all_dates = sorted(weekly.index.unique())
    for col in ['ic_composite', 'excess_top', 'excess_bottom', 'long_short']:
        piv = weekly.pivot_table(index='date', columns='anchor', values=col)
        print(f'\n--- {col} ---')
        print(f'{"A>B":<9}{"mean":>9}{"NW t":>7}{"boot 2.5%":>11}{"boot 97.5%":>11}{"p":>7}{"n":>6}')
        for i, a in enumerate(ANCHORS):
            for b in ANCHORS[i + 1:]:
                diff = pair_diff(piv, a, b, all_dates)
                obs, ci, p = month_boot(diff, RNG)
                _, t, n = nw_mean_t(diff)
                unit = BPS if col != 'ic_composite' else 1
                print(f'{a+"."+b:<9}{obs * unit:>9.2f}'
                      f'{t:>7.2f}{ci[0] * unit:>11.2f}'
                      f'{ci[1] * unit:>11.2f}{p:>7.3f}{n:>6d}')

    print('\n' + '=' * 78)
    print('D. stability across halves (mean per anchor; split 2020-01-01)')
    print('=' * 78)
    for col in ['ic_composite', 'excess_top', 'excess_bottom']:
        piv = weekly.pivot_table(index='date', columns='anchor', values=col)
        h1 = piv[piv.index < HALF_SPLIT]
        h2 = piv[piv.index >= HALF_SPLIT]
        frame = pd.DataFrame({'H1_mean': h1.mean(), 'H2_mean': h2.mean()})
        frame['sign_keep'] = (np.sign(frame['H1_mean']) == np.sign(frame['H2_mean']))
        print(f'\n--- {col} (H1 = 2014-2019, H2 = 2020-2026) ---')
        print(frame.round(4).to_string())

    print('\n' + '=' * 78)
    print('E. cross-anchor correlation of weekly series (position-aligned windows)')
    print('=' * 78)
    all_dates = sorted(weekly.index.unique())
    for col in ['long_bottom20', 'ic_composite']:
        piv = weekly.pivot_table(index='date', columns='anchor', values=col)
        print(f'\n--- {col}: correlation with position-aligned anchor windows ---')
        for a, b in zip(ANCHORS, ANCHORS[1:] + ANCHORS[:1]):
            d = pair_diff(piv, a, b, all_dates)
            pa = piv[a].reindex(d.index)
            pb_aligned = (pa - d).dropna()
            both = pd.concat([pa, pb_aligned], axis=1).dropna()
            if len(both) > 2:
                print(f'{a} vs {b}: r = {both.corr().iloc[0, 1]:.3f}  (n={len(both)})')

    print('\n' + '=' * 78)
    print('F. strict split-half test of the anchor effect (excess long bottom20%)')
    print('   per-anchor NW t inside each half + paired Mon-Fri diff inside each half')
    print('=' * 78)
    for half_name, mask in [('H1 (2014-2019)', weekly.index < HALF_SPLIT),
                            ('H2 (2020-2026)', weekly.index >= HALF_SPLIT)]:
        half = weekly[mask]
        print(f'\n--- {half_name}: excess long bottom20% per anchor (bps/week) ---')
        print(f'{"anchor":<8}{"mean":>9}{"NW t":>8}{"n":>6}')
        means = {}
        for a in ANCHORS:
            mu, t, n = nw_mean_t(half.loc[half['anchor'] == a, 'excess_bottom'])
            means[a] = mu
            print(f'{a:<8}{mu * BPS:>9.2f}{t:>8.2f}{n:>6d}')
        print('ranking: ' + ' > '.join(sorted(means, key=means.get, reverse=True)))
        piv_h = half.pivot_table(index='date', columns='anchor', values='excess_bottom')
        diff = pair_diff(piv_h, 'Mon', 'Fri', all_dates)
        obs, ci, p = month_boot(diff, RNG)
        _, t, n = nw_mean_t(diff)
        print(f'Mon-Fri paired in half: {obs * BPS:+.2f} bps  NW t={t:+.2f}  '
              f'boot 95% CI [{ci[0] * BPS:.1f}, {ci[1] * BPS:.1f}]  p={p:.3f}  n={n}')


if __name__ == '__main__':
    RNG = np.random.default_rng(SEED)
    main()
