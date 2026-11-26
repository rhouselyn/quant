"""Industry-neutralization quick check on the frozen Monday ens3 scores.

No retraining: replay the deployed top-N book on the ens3 test predictions
under three score transforms -

- raw:    fused score as produced (model already trained with eta2 penalty 1.0)
- demean: score minus its week x industry mean (portfolio-level neutralization)
- indz:   within-industry z-score per week (also equalizes industry spreads)

Same accounting as longonly_topn_sweep (equal weight, 10bps, close-to-close).
Registered 3-arm comparison read directly on test; paired weekly t vs raw.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import book, perf  # noqa: E402

RUN = 'real_hierarchical_580_path30_2004_mon_train0418_val1821_ens3'
UNIVERSE = Path('data/sw_580_observed_features_2004_mon_path30/universe.csv')
OUT = Path('outputs/industry_neutralize_quickcheck')
NS = [10, 20]


def eta2(g):
    """Share of score variance explained by industry means, one week."""
    z = (g.score - g.score.mean()) / (g.score.std(ddof=0) + 1e-12)
    by = z.groupby(g.industry_id)
    return float((by.size() * by.mean() ** 2).sum() / len(z))


def weekly_ic(g):
    return float(g.score.rank().corr(g.realized_return.rank()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    p = pd.read_parquet(Path('outputs') / RUN / 'predictions.parquet').dropna(subset=['score'])
    p['date'] = pd.to_datetime(p['date'])
    p['r'] = np.expm1(p.realized_return)
    ind = pd.read_csv(UNIVERSE)[['symbol', 'industry_id']]
    p = p.merge(ind, on='symbol', how='left')
    assert p.industry_id.notna().all(), 'universe.csv missing symbols'
    print(f'{RUN}: {p.date.nunique()} weeks, {p.groupby("date").symbol.size().mean():.0f} names/week')

    keyed = p.groupby(['date', 'industry_id']).score
    arms = {
        'raw': p.score,
        'demean': p.score - keyed.transform('mean'),
        'indz': (p.score - keyed.transform('mean')) / (keyed.transform(lambda s: s.std(ddof=0)) + 1e-12),
    }

    table, curves, ics = [], {}, {}
    for arm, score in arms.items():
        q = p.assign(score=score)
        q['rank'] = q.groupby('date').score.rank(ascending=False, method='first')
        e = q.groupby('date').apply(eta2)
        ic = q.groupby('date').apply(weekly_ic)
        ics[arm] = ic
        print(f'{arm:7s} eta2={e.mean():.4f}  weeklyIC={ic.mean():.4f}  '
              f'ICt={ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))):.2f}')
        for n in NS:
            b = book(q, n)
            table.append(dict(arm=arm, N=n, **perf(b)))
            curves[(arm, n)] = b.net

    tab = pd.DataFrame(table)
    tab.to_csv(OUT / 'table.csv', index=False)
    cols = ['arm', 'N', 'mean_bps', 't', 'sharpe', 'annual', 'cum', 'maxdd',
            'excess_bps', 'turnover', 'weeks']
    print('\n=== test, net of 10bps ===')
    print(tab[cols].round(3).to_string(index=False))

    print('\n=== paired weekly vs raw ===')
    for arm in ['demean', 'indz']:
        for n in NS:
            d = (curves[(arm, n)] - curves[('raw', n)]).dropna()
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            print(f'{arm} vs raw, N={n:2d}: {1e4 * d.mean():+7.2f} bps/wk  t={t:5.2f}  '
                  f'p={math.erfc(abs(t) / math.sqrt(2)):.3f}')
        dic = (ics[arm] - ics['raw']).dropna()
        t = dic.mean() / (dic.std(ddof=1) / np.sqrt(len(dic)))
        print(f'{arm} vs raw, weekly IC diff: {dic.mean():+.4f}  t={t:5.2f}')
    print('\nwrote', OUT / 'table.csv')


if __name__ == '__main__':
    main()
