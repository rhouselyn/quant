"""If the long side has no matched edge, can the short side be monetised legally?

Two zero-training ideas for a long-only Top-N book:

A. Width.  The short leg's deficit is the reliable quantity, so maybe the long ranking is
   only good in aggregate over a wide band rather than at the very top.  Sweep N.
B. Breadth timing.  A long-only book's only short is cash.  The model's own predicted
   gap between its top 20 and its bottom 20 is a lookahead-free read on how much bad
   news it sees; use it to scale exposure instead of a realised-vol target.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched_benchmark_reranking import COST, NDEC, TOP_N  # noqa: F401

DATA = Path('data/sw_580_observed_features/weekly.parquet')
ARMS = {
    'lambda1_s42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1',
    'lambda1_s43': 'real_hierarchical_580_h5_15ep_lambda1_s43',
    'stick1_cap': 'real_hierarchical_580_h5_15ep_lambda1_stick1_cap',
    'lambda0_frozen': 'real_hierarchical_580_h5_15ep_gatefrozen0',
}
NS = [10, 20, 30, 40, 60, 100, 150]


def prep(run):
    p = pd.read_parquet(Path('outputs') / run / 'predictions.parquet')
    p = p.dropna(subset=['score']).copy()
    p['date'] = pd.to_datetime(p['date'])
    u = pd.read_parquet(DATA)
    u['date'] = pd.to_datetime(u['date'])
    u = u[u.observed == 1][['date', 'symbol', 'amount']]
    p = p.merge(u, on=['date', 'symbol'], how='left')
    p['r'] = np.expm1(p.realized_return)
    p['pct'] = p.groupby('date').amount.rank(pct=True)
    p['dec'] = np.ceil(p.pct * NDEC).clip(1, NDEC)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def book(p, n, cost=True):
    rows, prev = [], set()
    for d, g in p.groupby('date'):
        head = g[g['rank'] <= n]
        mix = head.dec.value_counts(normalize=True).reindex(range(1, NDEC + 1)).fillna(0)
        bm = g.groupby('dec').r.mean().reindex(range(1, NDEC + 1))
        if bm.isna().any() or not np.isfinite(head.r).any():
            continue
        to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / n if prev else 1.0
        c = to * COST / 1e4 if cost else 0.0
        rows.append(dict(date=d, n=len(head), eligible=n,
                         net_all=((1 - c) * (1 + head.r.mean()) - 1 - g.r.mean()) * 1e4,
                         net_match=((1 - c) * (1 + head.r.mean()) - 1 - (bm * mix).sum()) * 1e4,
                         to=to))
        prev = set(head.symbol)
    return pd.DataFrame(rows).set_index('date')


def tstat(x):
    x = x.dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 5 else np.nan


def main():
    pd.set_option('display.width', 250)
    tab, breadth = [], []
    for arm, run in ARMS.items():
        p = prep(run)
        for n in NS:
            b = book(p, n)
            tab.append(dict(arm=arm, N=n, turnover=round(b.to.mean(), 2),
                            vs_all=round(b.net_all.mean(), 1), t_all=round(tstat(b.net_all), 2),
                            vs_match=round(b.net_match.mean(), 1), t_match=round(tstat(b.net_match), 2)))
        # B. breadth timing from the model's own predicted top-minus-bottom score gap
        s = p.groupby('date').score
        gap = p[p['rank'] <= 20].groupby('date').score.mean()
        bot = p[p.assign(rk=p.groupby('date').score.rank(ascending=True, method='first')).rk <= 20].groupby('date').score.mean()
        b = book(p, TOP_N, cost=True)
        z = ((gap - bot) - (gap - bot).expanding().mean() / (gap - bot).expanding().std()).clip(-2, 2)
        for k, lab in [(0.25, 'beta=1+0.25*z'), (0.5, 'beta=1+0.50*z')]:
            beta = (1 + k * z).clip(0, 1.2).shift(1).reindex(b.index).fillna(1.0)
            r = beta * b.net_all / 1e4
            flat = b.net_all / 1e4
            tab_d = dict(arm=arm, rule=lab, mean_bps=round(r.mean() * 1e4, 1),
                         sharpe=round(r.mean() / r.std(ddof=1) * np.sqrt(52), 2),
                         flat_mean=round(flat.mean() * 1e4, 1),
                         flat_sharpe=round(flat.mean() / flat.std(ddof=1) * np.sqrt(52), 2),
                         diff=round((r - flat).dropna().mean() * 1e4, 1),
                         t=round(tstat((r - flat).dropna()), 2))
            breadth.append(tab_d)
    print('=== A. book width, vs equal-weight and vs liquidity-matched (bps/week net) ===')
    print(pd.DataFrame(tab).to_string(index=False))
    print('\n=== B. breadth-timed exposure vs always-full ===')
    print(pd.DataFrame(breadth).to_string(index=False))


if __name__ == '__main__':
    main()
