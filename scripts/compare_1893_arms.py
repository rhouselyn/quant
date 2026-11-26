"""Compare the 1893-stock arms: long-only, long-short (default buffers), by year.

Books, all on the arm's own ens3 predictions (monopen `open_open` labels):

  long_rebal : weekly rebalance to Top-20 (the canonical selection book)
  long_buf   : Top-20 held, rank buffer 20/150 (repo default long_core/candidate)
  short_10   : fixed 10 shorted, rank buffer 10/100 (repo default short_core/candidate)
  ls         : (long_buf + short_10) / 2   -- the default-buffer long-short book

Validation and test are read from the per-epoch score dumps and concatenated in
date order, so holdings do not reset at the split seam.  The ens3 window is the
one recorded by each run's own ens3 build (best+/-1 by validation Sharpe), so no
selection information leaks from the test section.

Usage: python scripts/compare_1893_arms.py <run_dir> [<run_dir> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from longshort_yearbook import build_ens3, section_panel, st
from quant_mvp.long_only import (hold_short_target_backtest, hold_target_backtest,
                                 long_only_backtest, prepare_groups)

BUFFERS = dict(long_n=20, long_k=150, short_n=10, short_k=100)


def books(panel):
    g = prepare_groups(panel)
    rebal, _ = long_only_backtest(panel, top_n=BUFFERS['long_n'],
                                  cost_bps=10., groups=g)
    lc, _ = hold_target_backtest(panel, target_n=BUFFERS['long_n'],
                                 top_k=BUFFERS['long_k'], cost_bps=10., groups=g)
    sc, _ = hold_short_target_backtest(panel, target_n=BUFFERS['short_n'],
                                       top_k=BUFFERS['short_k'], cost_bps=10., groups=g)
    m = lc[['date', 'long_net_return']].merge(sc[['date', 'short_net_return']], on='date')
    m = m.merge(rebal[['date', 'long_net_return']].rename(
        columns={'long_net_return': 'rebal_net_return'}), on='date')
    m['ls'] = (m.long_net_return + m.short_net_return) / 2
    return m


def main():
    run_dirs = [Path(a) if Path(a).parts[0] == 'outputs' else Path('outputs') / a
                for a in sys.argv[1:]]
    rows, keep = [], {}
    for rd in run_dirs:
        val, test = section_panel(rd, 'val'), section_panel(rd, 'test')
        if val is None:
            print(f'[skip] {rd.name}: missing val_scores.parquet'); continue
        panel = pd.concat([val, test], ignore_index=True).sort_values('date')
        m = books(panel)
        m['year'] = pd.to_datetime(m.date).dt.year
        keep[rd.name] = m
        for label, sub in ([('验证', m[m.date.isin(val.date.unique())]),
                            ('测试', m[m.date.isin(test.date.unique())])] +
                           [(f'FY{y}', m[m.year == y]) for y in sorted(m.year.unique())]):
            rows.append(dict(arm=rd.name.replace('real_hierarchical_1893_', ''),
                             period=label, weeks=len(sub),
                             long_rebal_ann=st(sub.rebal_net_return)['ann'],
                             long_buf_ann=st(sub.long_net_return)['ann'],
                             short_ann=st(sub.short_net_return)['ann'],
                             ls_ann=st(sub.ls)['ann'], ls_sharpe=st(sub.ls)['sharpe'],
                             ls_maxdd=st(sub.ls)['maxdd'], ls_bps=st(sub.ls)['bps']))
        print(f'built {rd.name}: val {len(val.date.unique())}w, test {len(test.date.unique())}w')

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'outputs/compare_1893_arms.csv', index=False)
    pd.set_option('display.width', 220)

    print('\n=== 验证 / 测试（年化）===')
    sec = df[df.period.isin(['验证', '测试'])]
    for col in ('long_rebal_ann', 'long_buf_ann', 'short_ann', 'ls_ann'):
        print(f'\n-- {col} --')
        print(sec.pivot(index='period', columns='arm', values=col).round(4).to_string())
    print('\n-- 多空 Sharpe --')
    print(sec.pivot(index='period', columns='arm', values='ls_sharpe').round(3).to_string())
    print('\n-- 多空最大回撤 --')
    print(sec.pivot(index='period', columns='arm', values='ls_maxdd').round(3).to_string())

    print('\n=== 逐年多空年化 ===')
    yr = df[~df.period.isin(['验证', '测试'])]
    print(yr.pivot(index='period', columns='arm', values='ls_ann').round(3).to_string())
    print('\n=== 逐年多空 Sharpe ===')
    print(yr.pivot(index='period', columns='arm', values='ls_sharpe').round(2).to_string())

    print('\n=== 臂间配对（多空周收益，测试段）===')
    names = list(keep)
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = keep[names[i]], keep[names[j]]
            m = a[['date', 'ls']].merge(b[['date', 'ls']], on='date', suffixes=('_a', '_b')).dropna()
            d = (m.ls_a - m.ls_b).to_numpy()
            t = d.mean()/(d.std(ddof=1)/np.sqrt(len(d)))
            print(f'  {names[i]} - {names[j]}: {d.mean()*1e4:+6.1f} bps/wk  t={t:+5.2f}  '
                  f'win {np.mean(d > 0):.0%}  ({len(d)}w)')
    print('\nsaved outputs/compare_1893_arms.csv')


if __name__ == '__main__':
    main()
