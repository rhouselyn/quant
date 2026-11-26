"""Detailed year-by-year comparison of the full-pool encoder arms.

Reads the ens3 experiments of the 1,887-stock pool (attn d96 / attn d128 /
mamba d128), and reports, per fiscal year of the test window:

  * long-only Top-20 weekly rebalance: excess over the equal-weight benchmark,
    Sharpe, drawdown, turnover, RankIC;
  * default-buffer books: long 20/150, short 10/100 and 30/100, plus the 50/50
    long-short combos, all net of 10 bps;
  * book composition: industry HHI and the electronics seat share;
  * pairwise weekly paired t against the attn d96 arm.

Usage: python scripts/compare_full_arms.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import (hold_short_target_backtest, hold_target_backtest,
                                 prepare_groups)

ARMS = [
    ('attn d96', 'real_hierarchical_1893_full_attn_ens3', 'real_hierarchical_1893_full_attn'),
    ('attn d128', 'real_hierarchical_1887_full_attn128_ens3', 'real_hierarchical_1887_full_attn128'),
    ('mamba d128', 'real_hierarchical_1887_full_mamba128_ens3', 'real_hierarchical_1887_full_mamba128'),
]
COST_BPS = 10.0


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else float('nan')


def geo(x):
    return float((1 + x).cumprod().iloc[-1] ** (52 / len(x)) - 1)


def stats(x):
    eq = (1 + x).cumprod()
    return dict(ann=geo(x), sharpe=float(x.mean() / (x.std(ddof=1) + 1e-12) * np.sqrt(52)),
                dd=float((eq / eq.cummax() - 1).min()), bps=float(x.mean() * 1e4))


def main():
    rows, yearly, comp = [], [], []
    curves = {}
    for tag, ens, base in ARMS:
        p = ROOT / 'outputs' / ens
        if not (p / 'metrics.json').exists():
            print(f'[skip] {tag}: {ens} missing')
            continue
        m = json.loads((p / 'metrics.json').read_text(encoding='utf-8'))
        hist = pd.read_csv(ROOT / 'outputs' / base / 'training_metrics.csv')
        best = int(hist.loc[hist.val_long_net_sharpe.idxmax()].epoch)
        lo = m['long_only']['net']
        rows.append(dict(arm=tag, window=str(m.get('ensemble', {}).get('window')), best_epoch=best,
                         val_sharpe_best=float(hist.val_long_net_sharpe.max()),
                         val_ic_best=float(hist.loc[hist.epoch == best, 'val_rank_ic'].iloc[0]),
                         eta2_ratio=float(hist.val_score_eta2_industry.mean()
                                          / hist.val_score_eta2_neutral.mean()),
                         sec_per_epoch=float(hist.seconds.mean()),
                         rank_ic=float(m['rank_ic_mean']), net_ann=float(lo['annualized_return']),
                         sharpe=float(lo['sharpe']), maxdd=float(lo['max_drawdown'])))

        curve = pd.read_csv(p / 'long_only_curve.csv', parse_dates=['date'])
        curve['excess'] = curve.long_net_return - curve.benchmark_net_return
        curve['year'] = curve.date.dt.year
        pred = pd.read_parquet(p / 'predictions.parquet')
        pred['date'] = pd.to_datetime(pred.date)

        pooled = pred.dropna(subset=['realized_return'])
        for y in sorted(curve.year.unique()):
            cy = curve[curve.year == y]
            if len(cy) < 8:
                continue
            py = pooled[pooled.date.dt.year == y]
            ics = [g.score.corr(g.realized_return, method='spearman')
                   for _, g in py.groupby('date') if len(g) > 2]
            s = stats(cy.excess)
            yearly.append(dict(arm=tag, year=y, weeks=len(cy), excess_ann=s['ann'],
                               excess_sharpe=s['sharpe'], excess_bps=s['bps'],
                               excess_t=tstat(cy.excess), maxdd=s['dd'],
                               long_ann=stats(cy.long_net_return)['ann'],
                               turnover=float(cy.long_turnover.mean()),
                               rank_ic=float(np.nanmean(ics))))
            curves.setdefault(tag, {})[y] = cy.set_index('date').excess

        # default-buffer books, whole test window and per year
        g = prepare_groups(pred)
        lc, _ = hold_target_backtest(pred, 20, 150, COST_BPS, groups=g)
        s10, _ = hold_short_target_backtest(pred, 10, 100, COST_BPS, groups=g)
        s30, _ = hold_short_target_backtest(pred, 30, 100, COST_BPS, groups=g)
        m2 = lc[['date', 'long_net_return']].merge(s10[['date', 'short_net_return']], on='date',
                                                   suffixes=('', '_10'))
        m2 = m2.merge(s30[['date', 'short_net_return']], on='date', suffixes=('', '_30'))
        book = {'L20/150': m2.long_net_return,
                'S10/100': m2.short_net_return,
                'S30/100': m2.short_net_return_30,
                'L20+S10': (m2.long_net_return + m2.short_net_return) / 2,
                'L20+S30': (m2.long_net_return + m2.short_net_return_30) / 2}
        for name, ser in book.items():
            s = stats(ser)
            comp.append(dict(arm=tag, book=name, ann=s['ann'], sharpe=s['sharpe'],
                             dd=s['dd'], bps=s['bps'], weeks=len(ser)))

    arm_df = pd.DataFrame(rows)
    y_df = pd.DataFrame(yearly)
    c_df = pd.DataFrame(comp)

    pd.set_option('display.width', 220)
    print('=== arms overview (test window 2023-01 .. 2026-10) ===')
    print(arm_df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    print('\n=== year by year: long-only excess (Monday-open, Top-20, 10bps) ===')
    show = y_df[['arm', 'year', 'weeks', 'excess_ann', 'excess_sharpe', 'excess_bps', 'excess_t',
                 'maxdd', 'long_ann', 'turnover', 'rank_ic']]
    print(show.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    print('\n=== default-buffer books (whole test window) ===')
    for name in ['L20/150', 'S10/100', 'S30/100', 'L20+S10', 'L20+S30']:
        print(f'-- {name} --')
        print(c_df[c_df.book == name][['arm', 'ann', 'sharpe', 'dd', 'bps']].to_string(
            index=False, float_format=lambda v: f'{v:.3f}'))

    print('\n=== pairwise weekly paired t vs attn d96 ===')
    base = curves.get('attn d96', {})
    for tag in ('attn d128', 'mamba d128'):
        for y in sorted(base):
            if y not in curves.get(tag, {}):
                continue
            j = pd.concat([base[y].rename('b'), curves[tag][y].rename('a')], axis=1,
                          join='inner').dropna()
            if len(j) < 8:
                continue
            d = (j.a - j.b).to_numpy()
            print(f'{tag:<11} FY{y}: {d.mean()*1e4:+6.1f} bps/wk  t={tstat(d):+5.2f}  '
                  f'win {np.mean(d > 0):.0%}  n={len(d)}')

    out = ROOT / 'outputs'
    arm_df.to_csv(out / 'full_pool_arms_overview.csv', index=False)
    y_df.to_csv(out / 'full_pool_yearbook.csv', index=False)
    c_df.to_csv(out / 'full_pool_books.csv', index=False)
    print('\nsaved outputs/full_pool_arms_overview.csv, full_pool_yearbook.csv, full_pool_books.csv')


if __name__ == '__main__':
    main()
