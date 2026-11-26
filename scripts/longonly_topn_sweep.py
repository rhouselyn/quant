"""Top-N sweep, N = 1..20, replayed on saved predictions (no training).

For each N the strategy uses the same engine accounting as the width sweep:
equal-weight head, cost = (buys+sells)/N x 10bps, close-to-close proxy.
Select N on validation net Sharpe, read it on test, and paired-test the
validation winner against the deployed N=20 on both splits.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_width_breadth import COST  # noqa: E402

DATA = Path('data/sw_580_observed_features/weekly.parquet')
OUT = Path('outputs/topn_sweep')
ARMS = {
    'baseline': 'real_hierarchical_580_h5_15ep',
    'lambda1_s42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1',
}
NS = range(1, 21)
SPLITS = {'validation': 'validation_predictions.parquet', 'test': 'predictions.parquet'}


def prep(run, fname):
    p = pd.read_parquet(Path('outputs') / run / fname)
    p = p.dropna(subset=['score']).copy()
    p['date'] = pd.to_datetime(p['date'])
    u = pd.read_parquet(DATA)
    u['date'] = pd.to_datetime(u['date'])
    u = u[u.observed == 1][['date', 'symbol', 'amount']]
    p = p.merge(u, on=['date', 'symbol'], how='left')
    p['r'] = np.expm1(p.realized_return)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def book(p, n):
    rows, prev = [], set()
    for d, g in p.groupby('date'):
        head = g[g['rank'] <= n]
        if not np.isfinite(head.r).any():
            continue
        to = (len(set(head.symbol) - prev) + len(prev - set(head.symbol))) / n if prev else 1.0
        c = to * COST / 1e4
        net = (1 - c) * (1 + head.r.mean()) - 1
        rows.append(dict(date=d, net=net, excess=net - g.r.mean(), to=to))
        prev = set(head.symbol)
    return pd.DataFrame(rows).set_index('date')


def perf(b):
    x = b.net.dropna()
    mu, sd = x.mean(), x.std(ddof=1)
    eq = (1 + x).cumprod()
    return dict(mean_bps=1e4 * mu, t=mu / (sd / np.sqrt(len(x))),
                sharpe=mu / sd * np.sqrt(52), annual=(1 + mu) ** 52 - 1,
                cum=eq.iloc[-1] - 1, maxdd=(eq / eq.cummax() - 1).min(),
                excess_bps=1e4 * b.excess.mean(), turnover=b.to.mean(), weeks=len(b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table, curves, frames = [], {}, {}
    for arm, run in ARMS.items():
        for split, fname in SPLITS.items():
            p = frames[(arm, split)] = prep(run, fname)
            for n in NS:
                b = book(p, n)
                table.append(dict(arm=arm, split=split, N=n, **perf(b)))
                curves[(arm, split, n)] = b.net
    tab = pd.DataFrame(table)
    tab.to_csv(OUT / 'topn_table.csv', index=False)

    fig, axes = plt.subplots(1, len(ARMS), figsize=(7.2 * len(ARMS), 5.6), sharey=True)
    for ax, (arm, _) in zip(np.atleast_1d(axes), ARMS.items()):
        best_val = int(tab[(tab.arm == arm) & (tab.split == 'validation')]
                       .sort_values('sharpe').iloc[-1].N)
        cmap = plt.cm.viridis(np.linspace(0, 1, len(NS)))
        for n, col in zip(NS, cmap):
            s = (1 + curves[(arm, 'test', n)]).cumprod()
            lw, al, z = (2.8, 1.0, 5) if n == best_val else (0.9, 0.5, 2)
            ax.plot(s.index, s.values, color=col, lw=lw, alpha=al, zorder=z,
                    label=f'N={n}' if n in (1, 5, 10, 15, 20, best_val) else None)
        ub = frames[(arm, 'test')].groupby('date').r.mean()
        ub = ub[ub.index.isin(curves[(arm, 'test', 20)].index)]
        ax.plot((1 + ub).cumprod(), color='crimson', ls='--', lw=1.4,
                label='universe EW (gross)')
        ax.set_title(f'{arm}  test  (thick = best N on validation: {best_val})', fontsize=10)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
    fig.suptitle('Top-N equity curves N=1..20, net of 10bps, close-to-close proxy', y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / 'topn_equity.png', dpi=140, bbox_inches='tight')

    for split in SPLITS:
        print(f'\n=== {split} ===')
        cols = ['arm', 'N', 'mean_bps', 't', 'sharpe', 'annual', 'cum', 'maxdd',
                'excess_bps', 'turnover', 'weeks']
        print(tab[tab.split == split][cols].round(3).to_string(index=False))

    print('\n=== paired weekly, validation-best N vs deployed N=20 ===')
    for arm in ARMS:
        bv = int(tab[(tab.arm == arm) & (tab.split == 'validation')]
                 .sort_values('sharpe').iloc[-1].N)
        for split in SPLITS:
            d = (curves[(arm, split, bv)] - curves[(arm, split, 20)]).dropna()
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            p = math.erfc(abs(t) / math.sqrt(2))
            print(f'{arm:12s} N*={bv:2d} vs N=20, {split:10s}: '
                  f'{1e4 * d.mean():+7.2f} bps/wk  t={t:5.2f}  p={p:.3f}')
    print('\nwrote', OUT / 'topn_table.csv', 'and', OUT / 'topn_equity.png')


if __name__ == '__main__':
    main()
