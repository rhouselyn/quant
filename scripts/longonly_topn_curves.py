"""Pure long-only Top-N sweep, N=1..20, metric-vs-N curves (no training).

Replays saved predictions through the same accounting as
longonly_topn_sweep.book/perf: equal-weight head, cost = (buys+sells)/N x 10bps,
close-to-close proxy, excess vs the universe equal-weight mean.

Strategies: the deployed 3-seed z-score fused lambda=1 arm (highlighted), its
three single-seed members, and the lambda=0 frozen-gate reference. N is picked
on validation net Sharpe per strategy and read on test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import prep, book, perf, NS, SPLITS  # noqa: E402
from longonly_topn_ensemble import fused_frame, SEEDS  # noqa: E402

OUT = Path('outputs/topn_sweep')

FROZEN0 = 'real_hierarchical_580_h5_15ep_gatefrozen0'
ORDER = ['ensemble', 's42', 's43', 's44', 'lambda0_frozen']
LABEL = {
    'ensemble': '3-seed fused λ=1 (deployed)',
    's42': 'λ=1 seed 42',
    's43': 'λ=1 seed 43',
    's44': 'λ=1 seed 44',
    'lambda0_frozen': 'λ=0 frozen gates',
}


def frame(strat, fname):
    if strat == 'ensemble':
        return fused_frame(fname)
    run = FROZEN0 if strat == 'lambda0_frozen' else SEEDS[strat]
    return prep(run, fname)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    rows, curves, frames = [], {}, {}
    for strat in ORDER:
        for split, fname in SPLITS.items():
            p = frames[(strat, split)] = frame(strat, fname)
            for n in NS:
                b = book(p, n)
                curves[(strat, split, n)] = b.net
                rows.append(dict(strat=strat, split=split, N=n, **perf(b)))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / 'topn_curves_table.csv', index=False)

    best_val = {}
    for strat in ORDER:
        sub = tab[(tab.strat == strat) & (tab.split == 'validation')]
        best_val[strat] = int(sub.sort_values('sharpe').iloc[-1].N)

    colors = {'ensemble': '#43d19e', 's42': '#72b7ff', 's43': '#b08cff',
              's44': '#ffc857', 'lambda0_frozen': '#ff7f50'}
    width = {'ensemble': 2.8, 's42': 1.2, 's43': 1.2,
             's44': 1.2, 'lambda0_frozen': 1.6}

    panels = [
        ('excess_bps', 'Test 净超额 (bps/周)', None),
        ('sharpe', 'Test 净 Sharpe (年化)', None),
        ('maxdd', 'Test 最大回撤', 'pct'),
        ('turnover', 'Test 平均换手', None),
        ('cum', 'Test 净累计收益', 'pct'),
        ('annual', 'Test 净年化收益', 'pct'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (col, title, fmt) in zip(axes.ravel(), panels):
        for strat in ORDER:
            sub = tab[(tab.strat == strat) & (tab.split == 'test')].sort_values('N')
            y = sub[col].values * (100 if fmt == 'pct' else 1)
            ax.plot(sub.N, y, color=colors[strat], lw=width[strat],
                    label=LABEL[strat], zorder=5 if strat == 'ensemble' else 2)
        ax.axvline(best_val['ensemble'], color='#43d19e', ls=':', lw=1, alpha=0.7)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Top-N')
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
        if fmt == 'pct':
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    axes[0, 0].legend(fontsize=8, loc='best')
    fig.suptitle('纯多头 Top-N 扫描 N=1..20（单边 10bps，收盘到收盘；虚线=融合策略验证集选出的 N）',
                 fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(OUT / 'topn_curves.png', dpi=140, bbox_inches='tight')

    print('best N on validation net Sharpe:',
          {s: best_val[s] for s in ORDER})
    cols = ['N', 'mean_bps', 'excess_bps', 't', 'sharpe', 'cum', 'maxdd', 'turnover']
    for split in SPLITS:
        for strat in ORDER:
            print(f'\n=== {LABEL[strat]} · {split} ===')
            sub = tab[(tab.strat == strat) & (tab.split == split)][cols]
            print(sub.round(3).to_string(index=False))
    print('\nwrote', OUT / 'topn_curves_table.csv', 'and', OUT / 'topn_curves.png')


if __name__ == '__main__':
    main()
