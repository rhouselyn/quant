"""Industry concentration of the deployed Monday ens3 top-20 book (raw scores).

Per week: industry weights of the top-20 holdings, HHI, effective number of
industries (1/HHI), max industry share, industries represented. Benchmark for
a well-diversified book is uniform over 29 industries: HHI=1/29, effN=29.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RUN = 'real_hierarchical_580_path30_2004_mon_train0418_val1821_ens3'
UNIVERSE = Path('data/sw_580_observed_features_2004_mon_path30/universe.csv')
OUT = Path('outputs/industry_concentration_check')
N = 20
N_IND = 29


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    p = pd.read_parquet(Path('outputs') / RUN / 'predictions.parquet').dropna(subset=['score'])
    p['date'] = pd.to_datetime(p['date'])
    p = p.merge(pd.read_csv(UNIVERSE)[['symbol', 'industry_id']], on='symbol', how='left')
    p['r'] = np.expm1(p.realized_return)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')

    h = p[p['rank'] <= N]
    w = (h.groupby(['date', 'industry_id']).size() / N).reset_index(name='w')
    weekly = w.groupby('date').agg(
        hhi=('w', lambda x: (x ** 2).sum()),
        max_share=('w', 'max'),
        n_ind=('w', 'size'),
    )
    weekly['effN'] = 1 / weekly.hhi
    weekly.to_csv(OUT / 'weekly.csv')

    avg_w = w.groupby('industry_id').w.mean().sort_values(ascending=False)
    uniform = 1 / N_IND
    print(f'{RUN} top-{N}, {len(weekly)} weeks; uniform benchmark: HHI={uniform:.4f}, effN={N_IND}')
    print('\n=== weekly concentration summary ===')
    s = weekly[['hhi', 'effN', 'max_share', 'n_ind']]
    print(s.describe(percentiles=[.5, .9]).loc[['mean', '50%', '90%', 'max']].round(3).to_string())
    print('\nmax_share exceedance: >20%: {:.0%}  >30%: {:.0%}  >40%: {:.0%}'.format(
        (weekly.max_share > .2).mean(), (weekly.max_share > .3).mean(),
        (weekly.max_share > .4).mean()))

    print('\n=== average industry weight (top 8 of 29, uniform=3.4%) ===')
    print((avg_w.head(8) * 100).round(1).astype(str) + '%')
    print('bottom 4 avg weight:', ', '.join(
        f'{i}:{v * 100:.1f}%' for i, v in avg_w.tail(4).items()))
    n_heavy = (avg_w > 2 * uniform).sum()
    n_absent = (avg_w < uniform / 2).sum()
    print(f'industries >2x uniform: {n_heavy}, <0.5x uniform: {n_absent}')

    print('\n=== most concentrated weeks ===')
    top = weekly.nlargest(5, 'max_share')
    for d, r in top.iterrows():
        dom = w[w.date == d].nlargest(1, 'w').iloc[0]
        print(f'{d.date()}  max_share={r.max_share:.0%} (industry {int(dom.industry_id)})  '
              f'effN={r.effN:.1f}  n_ind={int(r.n_ind)}')

    recent = weekly.loc[weekly.index >= weekly.index.max() - pd.Timedelta(weeks=12)]
    print(f'\nlast 12 weeks: mean max_share={recent.max_share.mean():.0%}, '
          f'mean effN={recent.effN.mean():.1f}')
    print('\nwrote', OUT / 'weekly.csv')


if __name__ == '__main__':
    main()
