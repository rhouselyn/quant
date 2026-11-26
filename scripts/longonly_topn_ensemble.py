"""Top-N sweep on the three-seed score fusion of the deployed lambda=1 arm.

Each seed contributes its own selected checkpoint (s42 ep8, s43 ep6, s44 ep4).
Per week every seed's score is z-scored cross-sectionally (raw sds differ:
s44 is ~25% narrower) and the fused score is the mean of the three z-scores.
Same engine accounting as longonly_topn_sweep: equal weight, 10bps,
close-to-close proxy. Select N on validation, read on test, paired-test
against the fused N=20 and against each single seed at N=20.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, NS, SPLITS, book, perf, prep  # noqa: E402

OUT = Path('outputs/topn_sweep')
SEEDS = {
    's42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1',
    's43': 'real_hierarchical_580_h5_15ep_lambda1_s43',
    's44': 'real_hierarchical_580_h5_15ep_lambda1_s44',
}
NDEC = 10


def fused_frame(fname):
    base = None
    for tag, run in SEEDS.items():
        p = prep(run, fname)
        p['z'] = p.groupby('date').score.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        col = p[['date', 'symbol', 'z']].rename(columns={'z': tag})
        base = col if base is None else base.merge(col, on=['date', 'symbol'], how='inner')
    p = prep(SEEDS['s42'], fname)[['date', 'symbol', 'amount', 'r', 'realized_return']]
    p = p.merge(base, on=['date', 'symbol'], how='inner')
    p['score'] = p[['s42', 's43', 's44']].mean(axis=1)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def matched(p, n):
    rows, prev = [], set()
    for d, g in p.groupby('date'):
        h = g[g['rank'] <= n]
        if not np.isfinite(h.r).any():
            continue
        mix = (np.ceil(h.amount.rank(pct=True) * NDEC).clip(1, NDEC)
               .value_counts(normalize=True).reindex(range(1, NDEC + 1)).fillna(0))
        bm = g.assign(dec=np.ceil(g.amount.rank(pct=True) * NDEC).clip(1, NDEC)) \
              .groupby('dec').r.mean().reindex(range(1, NDEC + 1))
        if bm.isna().any():
            continue
        to = (len(set(h.symbol) - prev) + len(prev - set(h.symbol))) / n if prev else 1.0
        rows.append(((1 - to * COST / 1e4) * (1 + h.r.mean()) - 1 - (bm * mix).sum()) * 1e4)
        prev = set(h.symbol)
    s = pd.Series(rows)
    return s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table, curves, frames = [], {}, {}
    for split, fname in SPLITS.items():
        p = frames[split] = fused_frame(fname)
        print(f'{split}: fused coverage {p.groupby("date").symbol.size().mean():.1f} names/week, '
              f'{p.date.nunique()} weeks')
        for n in NS:
            b = book(p, n)
            table.append(dict(arm='lambda1_ens', split=split, N=n, **perf(b)))
            curves[(split, n)] = b.net
    tab = pd.DataFrame(table)
    tab.to_csv(OUT / 'topn_table_ensemble.csv', index=False)

    # single-seed reference rows at N=20
    for tag, run in SEEDS.items():
        for split, fname in SPLITS.items():
            b = book(prep(run, fname), 20)
            table.append(dict(arm=f'lambda1_{tag}', split=split, N=20, **perf(b)))
    tab = pd.DataFrame(table)
    tab.to_csv(OUT / 'topn_table_ensemble.csv', index=False)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    best_val = int(tab[(tab.arm == 'lambda1_ens') & (tab.split == 'validation')]
                   .sort_values('sharpe').iloc[-1].N)
    cmap = plt.cm.viridis(np.linspace(0, 1, len(NS)))
    for n, col in zip(NS, cmap):
        s = (1 + curves[('test', n)]).cumprod()
        lw, al, z = (2.8, 1.0, 5) if n == best_val else (0.9, 0.5, 2)
        ax.plot(s.index, s.values, color=col, lw=lw, alpha=al, zorder=z,
                label=f'N={n}' if n in (1, 5, 10, 15, 20, best_val) else None)
    ub = frames['test'].groupby('date').r.mean()
    ub = ub[ub.index.isin(curves[('test', 20)].index)]
    ax.plot((1 + ub).cumprod(), color='crimson', ls='--', lw=1.4, label='universe EW (gross)')
    ax.set_title(f'3-seed fused lambda=1, test (thick = best N on validation: {best_val})')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'topn_equity_ensemble.png', dpi=140, bbox_inches='tight')

    for split in SPLITS:
        print(f'\n=== {split} (fused) ===')
        cols = ['arm', 'N', 'mean_bps', 't', 'sharpe', 'annual', 'cum', 'maxdd',
                'excess_bps', 'turnover', 'weeks']
        print(tab[(tab.split == split) & (tab.arm == 'lambda1_ens')][cols].round(3).to_string(index=False))
    print('\n=== single seeds at N=20 (reference) ===')
    print(tab[tab.arm != 'lambda1_ens'][cols].round(3).to_string(index=False))

    print('\n=== paired weekly, fused ===')
    bv_note = f'best-val N={best_val}'
    for a, b_ in [(best_val, 20)]:
        for split in SPLITS:
            d = (curves[(split, a)] - curves[(split, b_)]).dropna()
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            print(f'N*={a} ({bv_note}) vs N=20, {split:10s}: '
                  f'{1e4 * d.mean():+7.2f} bps/wk  t={t:5.2f}  p={math.erfc(abs(t) / math.sqrt(2)):.3f}')
    print('\n=== fused N=20 vs each single seed N=20 (paired, test) ===')
    for tag, run in SEEDS.items():
        c_seed = book(prep(run, 'predictions.parquet'), 20).net
        d = (curves[('test', 20)] - c_seed).dropna()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        print(f'fused vs {tag}: {1e4 * d.mean():+7.2f} bps/wk  t={t:5.2f}  '
              f'p={math.erfc(abs(t) / math.sqrt(2)):.3f}')
    print('\n=== matched excess, fused (test) ===')
    for n in [5, 10, 13, 20, best_val if best_val not in (5, 10, 13, 20) else 15]:
        m, t = matched(frames['test'], n)
        print(f'N={n:2d}: {m:+6.1f} bps/wk  t={t:5.2f}')
    print('\nwrote', OUT / 'topn_table_ensemble.csv', 'and', OUT / 'topn_equity_ensemble.png')


if __name__ == '__main__':
    main()
