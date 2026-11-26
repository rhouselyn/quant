"""Sub-window validation selection study on the valdump retrain.

One model (monopen recipe, 15 epochs, seed 42; `monopen_valdump` run, a fresh
RNG replica of monopen_ep) whose per-epoch VALIDATION predictions are stored
(`val_scores.parquet`, the engine's new dump).  For each validation window:

    W1819  = 2018-01 .. 2019-12   (~104 weeks)
    W20    = 2020-01 .. 2020-12   (~52 weeks)
    Wfull  = 2018-01 .. 2021-01   (all 157 weeks, the frozen protocol)

pick argmax epoch by val-window long-only net Sharpe, take best +/-1, build
the cross-sectional-z equal-weight ensemble from that epoch set's TEST scores,
backtest the full test window, and compare the three deployments with weekly
paired t-tests (each selection vs the frozen full-window one), plus a
per-year breakdown.

Run:  python scripts/val_subwindow_selection_study.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.long_only import long_only_backtest

RUN = 'outputs/real_hierarchical_580_path30_2004_train0418_val1821_monopen_valdump'
WINDOWS = {'W1819': ('2018-01-01', '2019-12-31'),
           'W20': ('2020-01-01', '2020-12-31'),
           'Wfull': ('2018-01-01', '2021-12-31')}


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def ens_pred(scores, epochs):
    s = scores[scores.epoch.isin(epochs)].copy()
    s['z'] = s.groupby(['epoch', 'date']).score.transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12))
    return s.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', 'mean'), realized_return=('realized_return', 'first'))


def window_of(best, n):
    if best >= n:
        return list(range(n - 2, n + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n)})


def main():
    d = Path(RUN)
    cfg = yaml.safe_load((d / 'config.yaml').read_text(encoding='utf-8'))
    vs = pd.read_parquet(d / 'val_scores.parquet')
    vs['date'] = pd.to_datetime(vs.date)
    sc = pd.read_parquet(d / 'epoch_scores.parquet')
    sc['date'] = pd.to_datetime(sc.date)
    n = int(vs.epoch.max())
    print(f'valdump run: {n} epochs, val weeks {vs.date.nunique()} '
          f'({vs.date.min().date()}..{vs.date.max().date()}), test weeks {sc.date.nunique()}')

    val_curves = {}
    for e in range(1, n + 1):
        c, _ = long_only_backtest(vs[vs.epoch == e][['date', 'symbol', 'score', 'realized_return']],
                                  cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
        val_curves[e] = c

    books = {}
    for w, (lo, hi) in WINDOWS.items():
        best, bs = None, -9e9
        for e in range(1, n + 1):
            m = (val_curves[e].date >= lo) & (val_curves[e].date <= hi)
            r = val_curves[e].loc[m, 'long_net_return']
            sh = r.mean() / (r.std() + 1e-12) * np.sqrt(52)
            if sh > bs:
                bs, best = sh, e
        eps = window_of(best, n)
        curve, long = long_only_backtest(ens_pred(sc, eps), cfg['long_top_n'],
                                         cfg['transaction_cost_bps'], 52)
        ex = curve.long_net_return - curve.benchmark_net_return
        books[w] = dict(best=best, epochs=eps, curve=curve, sharpe=long['net']['sharpe'],
                        ann=long['net']['annualized_return'], maxdd=long['net']['max_drawdown'],
                        bps=float(ex.mean() * 1e4), t=tstat(ex),
                        turnover=float(curve.long_turnover.mean()))
        print(f"{w}: argmax epoch {best} -> {eps} | val-window Sharpe {bs:.3f} | "
              f"test Sharpe {long['net']['sharpe']:.3f}, ann {long['net']['annualized_return']:+.1%}, "
              f"excess {books[w]['bps']:+.1f} bps/w (t={books[w]['t']:+.2f})")

    base = books['Wfull']['curve']
    print('\n=== paired weekly vs Wfull (frozen protocol), test window ===')
    for w in ['W1819', 'W20']:
        c = books[w]['curve']
        common = c.date.isin(base.date)
        diff = (c.loc[common, 'long_net_return'].to_numpy() - c.loc[common, 'benchmark_net_return'].to_numpy()) \
             - (base.loc[base.date.isin(c.date), 'long_net_return'].to_numpy()
                - base.loc[base.date.isin(c.date), 'benchmark_net_return'].to_numpy())
        print(f'{w} - Wfull: {diff.mean() * 1e4:+.1f} bps/wk, t={tstat(diff):+.2f}, win {np.mean(diff > 0):.0%}')

    print('\n=== per-year net excess bps (rows) x selection (cols) ===')
    tab = {}
    for w, b in books.items():
        c = b['curve'].copy()
        c['year'] = c.date.dt.year
        tab[w] = c.groupby('year').excess.mean() * 1e4
    yearly = pd.DataFrame(tab).round(1)
    yearly['benchmark_ann%'] = books['Wfull']['curve'].assign(
        year=lambda x: x.date.dt.year).groupby('year').benchmark_net_return.apply(lambda r: ((1 + r).prod() - 1) * 100).round(1)
    print(yearly.to_string())
    yearly.to_csv('outputs/val_subwindow_selection_yearly.csv')


if __name__ == '__main__':
    main()
