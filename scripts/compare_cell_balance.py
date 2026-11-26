"""Paired read of the cell-balanced arm against the unweighted attn128 baseline.

Both arms use the same 1,893-stock cache, split and recipe; the only change is
``cell_balanced_weight``.  The primary read is the weekly paired difference of
the Top-20 net excess (Monday-open labels, 10 bps) on the ens3 test curves, one
line per seed plus a seed-average line.  Training diagnostics (best-epoch
RankIC, eta-squared ratio) and the book's industry HHI are printed alongside so
a return change can be separated from a balance change.

Usage: python scripts/compare_cell_balance.py [--start 2023-01-01]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARM = 'real_hierarchical_1893_cellbal_a05_2021split'
BASE = 'real_hierarchical_1893_attn128_2021split'
SEEDS = (42, 43, 44)
UNIVERSE = ROOT / 'data/sw_1893_full_2004_fri_path30/universe.csv'
OUT = ROOT / 'outputs/compare_cell_balance.csv'


def run_name(base, seed):
    return base if seed == 42 else f'{base}_s{seed}'


def curve(seed_name):
    for suffix in ('_ens3', ''):
        path = ROOT / 'outputs' / f'{seed_name}{suffix}' / 'long_only_curve.csv'
        if path.exists():
            frame = pd.read_csv(path, parse_dates=['date'])
            frame['excess'] = frame.long_net_return - frame.benchmark_net_return
            return frame
    return None


def diagnostics(run):
    path = ROOT / 'outputs' / run / 'metrics.json'
    hist_path = ROOT / 'outputs' / run / 'training_metrics.csv'
    if not (path.exists() and hist_path.exists()):
        return None
    metrics = json.loads(path.read_text(encoding='utf-8'))
    hist = pd.read_csv(hist_path)
    best = int(metrics.get('best_epoch') or hist.val_long_net_sharpe.idxmax() + 1)
    row = hist.loc[hist.epoch == best]
    if row.empty:
        row = hist.loc[[hist.val_long_net_sharpe.idxmax()]]
    row = row.iloc[0]
    eta2 = float(row.val_score_eta2_industry / row.val_score_eta2_neutral) \
        if float(row.val_score_eta2_neutral) > 0 else float('nan')
    return dict(best_epoch=best, val_rank_ic=float(row.val_rank_ic),
                val_sharpe=float(row.val_long_net_sharpe), eta2_ratio=eta2)


def book_hhi(run):
    path = ROOT / 'outputs' / run / 'predictions.parquet'
    if not path.exists():
        return None
    pred = pd.read_parquet(path).dropna(subset=['score'])
    pred['date'] = pd.to_datetime(pred.date)
    pred = pred.merge(pd.read_csv(UNIVERSE)[['symbol', 'industry_id']],
                      on='symbol', how='left')
    pred['rank'] = pred.groupby('date').score.rank(ascending=False, method='first')
    head = pred[pred['rank'] <= 20]
    weights = head.groupby(['date', 'industry_id']).size().div(20)
    hhi = weights.groupby('date').apply(lambda x: (x ** 2).sum())
    return dict(hhi=float(hhi.mean()),
                industries=float(weights.groupby('date').size().mean()),
                max_share=float(weights.groupby('date').max().mean()))


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--start', default='2023-01-01')
    args = ap.parse_args()
    start = pd.Timestamp(args.start)

    rows, diffs = [], {}
    for seed in SEEDS:
        arm_name = run_name(ARM, seed)
        base_name = run_name(BASE, seed)
        arm = curve(arm_name)
        base = curve(base_name)
        if arm is None or base is None:
            print(f'[skip] seed {seed}: missing curve '
                  f'(arm={arm is not None}, base={base is not None})')
            continue
        merged = arm[['date', 'excess', 'long_net_return', 'long_turnover']].merge(
            base[['date', 'excess', 'long_net_return', 'long_turnover']],
            on='date', suffixes=('_arm', '_base'))
        merged = merged[merged.date >= start].dropna()
        if len(merged) < 8:
            print(f'[skip] seed {seed}: only {len(merged)} overlapping weeks')
            continue
        diff = merged.excess_arm - merged.excess_base
        diffs[seed] = diff.rename(seed)
        rows.append(dict(seed=seed, weeks=len(merged),
                         arm_excess_bps=float(merged.excess_arm.mean() * 1e4),
                         base_excess_bps=float(merged.excess_base.mean() * 1e4),
                         diff_bps=float(diff.mean() * 1e4), t=tstat(diff),
                         win=float((diff > 0).mean()),
                         arm_turnover=float(merged.long_turnover_arm.mean()),
                         base_turnover=float(merged.long_turnover_base.mean())))
        print(f'seed {seed}: {len(merged)}w  arm {rows[-1]["arm_excess_bps"]:+.1f} bps  '
              f'base {rows[-1]["base_excess_bps"]:+.1f} bps  '
              f'diff {rows[-1]["diff_bps"]:+.1f} bps  t={rows[-1]["t"]:+.2f}  '
              f'win={rows[-1]["win"]:.0%}  turnover {rows[-1]["arm_turnover"]:.3f}/'
              f'{rows[-1]["base_turnover"]:.3f}')

    if not rows:
        print('no complete seed pairs; train the arm first')
        return 1

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    if diffs:
        average = pd.concat(diffs.values(), axis=1).mean(axis=1)
        print(f'\nseed-average diff: {average.mean() * 1e4:+.1f} bps/wk  '
              f't={tstat(average):+.2f}  weeks={len(average)}  '
              f'win={float((average > 0).mean()):.0%}')

    print('\n=== training diagnostics (best validation epoch) ===')
    for seed in SEEDS:
        arm_name = run_name(ARM, seed)
        base_name = run_name(BASE, seed)
        a, b = diagnostics(arm_name), diagnostics(base_name)
        if a is None or b is None:
            print(f'seed {seed}: diagnostics missing')
            continue
        print(f'seed {seed}: arm  best={a["best_epoch"]:2d} valIC={a["val_rank_ic"]:.4f} '
              f'eta2={a["eta2_ratio"]:.2f} valSharpe={a["val_sharpe"]:.2f}')
        print(f'         base best={b["best_epoch"]:2d} valIC={b["val_rank_ic"]:.4f} '
              f'eta2={b["eta2_ratio"]:.2f} valSharpe={b["val_sharpe"]:.2f}')

    print('\n=== test-book industry concentration (ens3) ===')
    for seed in SEEDS:
        arm_name = run_name(ARM, seed)
        base_name = run_name(BASE, seed)
        a, b = book_hhi(arm_name + '_ens3'), book_hhi(base_name + '_ens3')
        if a is None or b is None:
            print(f'seed {seed}: book diagnostics missing')
            continue
        print(f'seed {seed}: arm  HHI={a["hhi"]:.4f} industries={a["industries"]:.1f}/20 '
              f'max={a["max_share"]:.1%}')
        print(f'         base HHI={b["hhi"]:.4f} industries={b["industries"]:.1f}/20 '
              f'max={b["max_share"]:.1%}')

    print(f'\nwrote {OUT}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
