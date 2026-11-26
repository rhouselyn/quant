"""Zero-training diagnostic: does the relative top-20% signal behave the same
in up-market and down-market weeks?

The concern: extreme_score_loss labels are cross-sectional ranks, so in a week
where the whole market falls, the "best" 20% are merely the smallest losers.
If the score pattern that identifies relative winners differs across regimes
(high-beta momentum names in up weeks vs low-beta defenders in down weeks)
and the model cannot see the market state (relation gates frozen), the score
is an average of two regime patterns and IC should degrade in down weeks.

For each run this script splits test-window Fridays by the equal-weight market
return of the coming week (the realised benchmark the backtest measures against),
then reports per-regime mean RankIC with Newey-West t-stats, quintile monotonicity,
and the top-20% book's absolute and excess return per regime.

Run:  python scripts/regime_ic_diagnostic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NW_LAG = 5

RUNS = [
    ('fri_path_2014 ens3 (test 2024-2026)',
     'outputs/real_hierarchical_580_fri_path_2014_15ep_ens3'),
    ('t2224 ens3 (test 2022-2023, includes 2022 bear)',
     'outputs/real_hierarchical_580_fri_path_2014_t2224_15ep_ens3'),
]
MARKET_CSV = 'data/sw_580_observed_features_2014_path/market_features.csv'


def nw_t(x):
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    mu = x.mean()
    e = x - mu
    s = (e @ e) / n
    for lag in range(1, NW_LAG + 1):
        s += 2.0 * (1.0 - lag / (NW_LAG + 1)) * (e[lag:] @ e[:-lag]) / n
    return mu, mu / np.sqrt(s / n), n


def main():
    market = pd.read_csv(MARKET_CSV, parse_dates=['date']).set_index('date')
    mret = market['market_ret1']  # equal-weight market weekly return (simple)
    for label, run in RUNS:
        pred = pd.read_parquet(Path(run) / 'predictions.parquet')
        if pred.empty:
            print(f'{label}: no predictions'); continue
        pred['date'] = pd.to_datetime(pred['date'])
        rows = []
        for t, cs in pred.groupby('date'):
            if t not in mret.index or len(cs) < 50:
                continue
            cs = cs.dropna(subset=['score', 'realized_return'])
            if len(cs) < 50:
                continue
            r = np.expm1(cs['realized_return'])  # log -> simple
            ic = cs['score'].corr(cs['realized_return'], method='spearman')
            k = max(1, int(round(len(cs) * 0.2)))
            top = cs.nlargest(k, 'score')['realized_return']
            rows.append(dict(
                date=t, mret=float(mret.loc[t]), ic=float(ic),
                n=len(cs), top_abs=float(np.expm1(top.mean())),
                top_excess=float(np.expm1(top.mean()) - r.mean())))
        df = pd.DataFrame(rows).set_index('date').sort_index()
        up = df[df.mret > 0]
        dn = df[df.mret <= 0]
        print(f'\n=== {label}  ({len(df)} test Fridays, {df.index.min().date()} .. '
              f'{df.index.max().date()}) ===')
        print(f'up weeks   n={len(up):>3}  market mean {up.mret.mean():+.4f}')
        m, t, _ = nw_t(up.ic)
        print(f'  RankIC {m:+.4f} (t={t:+.2f})   top20% abs {up.top_abs.mean():+.4f} '
              f'excess {up.top_excess.mean():+.4f}')
        print(f'down weeks n={len(dn):>3}  market mean {dn.mret.mean():+.4f}')
        m, t, _ = nw_t(dn.ic)
        print(f'  RankIC {m:+.4f} (t={t:+.2f})   top20% abs {dn.top_abs.mean():+.4f} '
              f'excess {dn.top_excess.mean():+.4f}')
        m1, _, n1 = nw_t(up.ic); m2, _, n2 = nw_t(dn.ic)
        se1 = up.ic.std() / np.sqrt(len(up)); se2 = dn.ic.std() / np.sqrt(len(dn))
        tdiff = (m1 - m2) / np.sqrt(se1 ** 2 + se2 ** 2) if n1 > 2 and n2 > 2 else np.nan
        print(f'IC gap up-down = {m1 - m2:+.4f} (t={tdiff:+.2f})')
        print('market-return quintile -> RankIC / top20% excess')
        qs = pd.qcut(df.mret, 5, labels=False, duplicates='drop')
        for q, g in df.groupby(qs):
            m, t, _ = nw_t(g.ic)
            print(f'  Q{q + 1} mret {g.mret.mean():+.4f}  n={len(g):>3}  '
                  f'IC {m:+.4f} (t={t:+.2f})  excess {g.top_excess.mean():+.4f}')
        worst = df.nsmallest(max(3, len(df) // 20), 'mret')  # worst ~5% weeks
        m, t, _ = nw_t(worst.ic)
        print(f'worst {len(worst)} weeks (mret {worst.mret.mean():+.4f}): '
              f'IC {m:+.4f} (t={t:+.2f})  top20% abs {worst.top_abs.mean():+.4f} '
              f'excess {worst.top_excess.mean():+.4f}')


if __name__ == '__main__':
    main()
