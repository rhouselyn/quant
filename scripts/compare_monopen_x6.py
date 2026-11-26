"""Compare the monopen_x6 arm (30 + 6 probe factors) against the matched
monopen_ep control (30 features, identical recipe/split/seed), Monday-open
execution throughout.

Reads each run's metrics.json (test-window long-only book, RankIC) and
long_only_curve.csv (weekly net returns), then reports:

* headline table: test net excess bps/week, net Sharpe, maxdd, turnover,
  RankIC, best epoch (selection = val long net Sharpe);
* weekly paired test on net excess (x6 minus control) over the test window,
  overall and by calendar half, plus win rate;
* per-epoch validation RankIC of both runs (selection-metric context).

Usage:  python scripts/compare_monopen_x6.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('outputs')
X6 = ROOT / 'real_hierarchical_580_path30_2004_train0418_val1821_monopen_x6'
BASE = ROOT / 'real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep'
PPY = 52


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def head(run):
    m = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    lo = m['long_only']['net']
    lo_g = m['long_only'].get('gross', {})
    bm = m['long_only'].get('benchmark', {})
    return dict(
        status=m.get('status'), best_epoch=m.get('best_epoch'),
        rank_ic=m.get('rank_ic_mean'),
        net_ann=lo.get('annualized_return'), net_sharpe=lo.get('sharpe'),
        net_maxdd=lo.get('max_drawdown'),
        gross_ann=lo_g.get('annualized_return'), gross_sharpe=lo_g.get('sharpe'),
        bench_ann=bm.get('annualized_return'),
        turnover=None)


def curve_excess(run):
    c = pd.read_csv(run / 'long_only_curve.csv', parse_dates=['date'])
    ex = c.long_net_return - c.benchmark_net_return
    return c.assign(excess=ex)


def main():
    hx, hb = head(X6), head(BASE)
    cx, cb = curve_excess(X6), curve_excess(BASE)
    assert (cx.date.values == cb.date.values).all(), 'curve calendars differ'

    def tobps(x):
        return float(x) * 1e4

    rows = []
    for label, h, c in [('monopen_x6 (36f)', hx, cx), ('monopen_ep (30f)', hb, cb)]:
        rows.append(dict(arm=label, best_epoch=h['best_epoch'], rank_ic=round(h['rank_ic'], 4),
                         net_ann=round(h['net_ann'], 4), net_sharpe=round(h['net_sharpe'], 3),
                         net_maxdd=round(h['net_maxdd'], 4),
                         gross_ann=round(h['gross_ann'], 4), bench_ann=round(h['bench_ann'], 4),
                         excess_bps_w=round(tobps(c.excess.mean()), 1),
                         excess_t=round(tstat(c.excess), 2),
                         turnover=round(float(c.long_turnover.mean()), 3)))
    tbl = pd.DataFrame(rows)
    print('=== test window, Monday-open execution, Top-20 equal weight, 10bps ===')
    print(tbl.to_string(index=False))

    d = (cx.excess - cb.excess).to_numpy()
    mid = len(d) // 2
    print(f'\n=== paired weekly (x6 - control), {len(d)} test weeks ===')
    print(f'overall: {tobps(d.mean()):+.1f} bps/week, t={tstat(d):+.2f}, win {np.mean(d > 0):.0%}')
    print(f'first half: {tobps(d[:mid].mean()):+.1f} (t={tstat(d[:mid]):+.2f}), '
          f'second half: {tobps(d[mid:].mean()):+.1f} (t={tstat(d[mid:]):+.2f})')
    d30 = pd.Series(d[-30:])
    print(f'last 30 weeks: {tobps(d30.mean()):+.1f} (t={tstat(d30):+.2f})')

    # per-epoch validation RankIC (selection-metric context)
    for label, run in [('x6', X6), ('ep(30f)', BASE)]:
        tm = pd.read_csv(run / 'training_metrics.csv')
        col = [c for c in tm.columns if 'val' in c and 'rank' in c.lower()]
        if col:
            s = tm[col[0]]
            print(f'val RankIC {label}: best-epoch value {s.iloc[hx["best_epoch"] - 1]:.4f}'
                  if label == 'x6' else
                  f'val RankIC {label}: best-epoch value {s.iloc[hb["best_epoch"] - 1]:.4f}'
                  f' | max {s.max():.4f} @ epoch {int(s.idxmax()) + 1}')
    out = pd.DataFrame(dict(date=cx.date, x6_excess=cx.excess, base_excess=cb.excess,
                            diff=d)).to_csv(ROOT / 'monopen_x6_vs_ep_paired.csv', index=False)
    print(f'\nwrote {ROOT / "monopen_x6_vs_ep_paired.csv"}')


if __name__ == '__main__':
    main()
