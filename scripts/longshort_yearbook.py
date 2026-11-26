"""Validation + test, year-by-year book comparison for derived monopen arms.

Builds each arm's ens3 (best+/-1 epoch window, cross-sectional z then equal
weight) on BOTH the validation and the test section from the per-epoch score
dumps, concatenates them in date order, and runs one continuous book across
the whole span so holdings do not reset at the val/test seam.  Books:

  long  : Top-20 held, rank buffer 20/150 (repo default long_core/candidate)
  short : fixed 10 shorted, rank buffer 10/100 (repo default short_core/candidate)
  combo : 50/50 capital, (long_net + short_net) / 2

Returns come from the arm's own predictions (monopen `open_open` labels), so
the accounting is identical across arms and matches the canonical ledger.

Usage: python scripts/longshort_yearbook.py <run1> [<run2> ...]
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


def per_date_rank_ic(pred):
    ics = {}
    for date, g in pred.groupby('date'):
        v = g.dropna(subset=['realized_return'])
        ics[date] = float(v.score.corr(v.realized_return, method='spearman')) if len(v) > 2 else np.nan
    return pd.Series(ics)


def build_ens3(scores, window):
    sel = scores[scores.epoch.isin(window)].copy()
    sel['z'] = sel.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = sel.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', 'mean'), realized_return=('realized_return', 'first'))
    ens['rank_ic'] = ens['date'].map(per_date_rank_ic(ens))
    return ens[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]


def section_panel(run_dir, section):
    fname = {'val': 'val_scores.parquet', 'test': 'epoch_scores.parquet'}[section]
    ep = Path('outputs') / run_dir.name / fname
    if not ep.exists():
        return None
    window = json.loads((Path('outputs') / (run_dir.name + '_ens3') / 'metrics.json')
                        .read_text(encoding='utf-8')).get('ensemble', {}).get('window')
    return build_ens3(pd.read_parquet(ep), window)


def st(x):
    if len(x) < 3:
        return dict(ann=float('nan'), sharpe=float('nan'), maxdd=float('nan'), bps=float('nan'))
    e = (1 + x).cumprod()
    return dict(ann=float(e.iloc[-1] ** (52 / len(x)) - 1),
                sharpe=float(x.mean() / (x.std(ddof=1) + 1e-12) * np.sqrt(52)),
                maxdd=float((e / e.cummax() - 1).min()),
                bps=float(x.mean() * 1e4))


def books(panel):
    g = prepare_groups(panel)
    lc, lm = hold_target_backtest(panel, target_n=20, top_k=150, cost_bps=10., groups=g)
    sc, sm = hold_short_target_backtest(panel, target_n=10, top_k=100, cost_bps=10., groups=g)
    m = lc[['date', 'long_net_return']].merge(sc[['date', 'short_net_return']], on='date')
    m['ls'] = (m.long_net_return + m.short_net_return) / 2
    return m, lm, sm


def main():
    runs = [Path(a) for a in sys.argv[1:]]
    out_rows, year_rows = [], []
    for run_dir in runs:
        val, test = section_panel(run_dir, 'val'), section_panel(run_dir, 'test')
        if val is None:
            print(f'[skip] {run_dir.name}: no val_scores.parquet'); continue
        panel = pd.concat([val, test], ignore_index=True).sort_values('date')
        m, lm, sm = books(panel)
        m['year'] = pd.to_datetime(m.date).dt.year
        for label, sub in ([('validation', m[m.date.isin(val.date.unique())]),
                            ('test', m[m.date.isin(test.date.unique())])] +
                           [(f'FY{y}', m[m.year == y]) for y in sorted(m.year.unique())]):
            out_rows.append(dict(arm=run_dir.name.replace('real_hierarchical_580_', ''),
                                 period=label, weeks=len(sub),
                                 long_ann=st(sub.long_net_return)['ann'],
                                 long_bps=st(sub.long_net_return)['bps'],
                                 short_bps=st(sub.short_net_return)['bps'],
                                 ls_ann=st(sub.ls)['ann'], ls_sharpe=st(sub.ls)['sharpe'],
                                 ls_maxdd=st(sub.ls)['maxdd'], ls_bps=st(sub.ls)['bps']))
        print(f'built {run_dir.name}: val={len(val.date.unique())}w test={len(test.date.unique())}w')
    df = pd.DataFrame(out_rows)
    df.to_csv(ROOT / 'outputs/longshort_yearbook.csv', index=False)
    pd.set_option('display.width', 200)
    print('\n=== validation / test ===')
    print(df[df.period.isin(['validation', 'test'])].to_string(
        index=False, float_format=lambda v: f'{v:.3f}'))
    print('\n=== by fiscal year ===')
    print(df[~df.period.isin(['validation', 'test'])].to_string(
        index=False, float_format=lambda v: f'{v:.3f}'))
    print('\nsaved outputs/longshort_yearbook.csv')


if __name__ == '__main__':
    main()
