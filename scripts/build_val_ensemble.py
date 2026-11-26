"""Build a 3-seed validation-window ensemble book (zero training).

Mirrors ensemble_best_window + merge_seed_runs, but on val_scores.parquet:
per seed take best val epoch +/-1, z-score per epoch/date, average; then
z-score per seed/date and average across seeds.  Used to choose a bucket
allocation on validation before reading the test window once.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'scripts'))
from ensemble_best_window import pick_epochs  # noqa: E402
from quant_mvp.long_only import long_only_backtest  # noqa: E402


def one_seed(run, rule):
    out = ROOT / 'outputs' / run
    training = pd.read_csv(out / 'training_metrics.csv')
    best, window = pick_epochs(training, rule)
    val = pd.read_parquet(out / 'val_scores.parquet')
    sel = val[val.epoch.isin(window)].copy()
    sel['z'] = sel.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = sel.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', 'mean'), realized_return=('realized_return', 'first'),
        tradable=('tradable', 'first'))
    print(f'{run}: best epoch {best}, window {window}, rows {len(ens)}')
    return ens, best, window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', default=[
        'abl2000_base', 'abl2000_base_s43', 'abl2000_base_s44'])
    ap.add_argument('--out', default='abl2000_base_3seed_val')
    ap.add_argument('--rule', default='window', choices=['window', 'window3'])
    args = ap.parse_args()
    frames, meta = [], []
    for run in args.seeds:
        ens, best, window = one_seed(run, args.rule)
        frames.append(ens)
        meta.append(dict(run=run, best_epoch=best, window=window))
    merged = frames[0][['date', 'symbol', 'realized_return', 'tradable']].copy()
    zs = []
    for i, f in enumerate(frames):
        z = f.groupby('date').score.transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
        zs.append(z.rename(f'z{i}'))
    zdf = pd.concat([frames[0][['date', 'symbol']]] + zs, axis=1)
    zcols = [c for c in zdf.columns if c.startswith('z')]
    merged = merged.merge(zdf, on=['date', 'symbol'], how='left')
    merged['score'] = merged[zcols].mean(axis=1)
    merged['rank_ic'] = np.nan
    pred = merged[['date', 'symbol', 'score', 'realized_return', 'tradable']].dropna(
        subset=['score'])
    out = ROOT / 'outputs' / args.out
    if out.exists():
        raise FileExistsError(f'{out} exists')
    out.mkdir()
    cfg = yaml.safe_load((ROOT / 'outputs' / args.seeds[0] / 'config.yaml').read_text(
        encoding='utf-8'))
    cfg_out = dict(cfg, parent_run=args.out, validation_ensemble=meta,
                   validation_rule=args.rule)
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    pred.to_parquet(out / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(pred, cfg['long_top_n'],
                                     cfg['transaction_cost_bps'], 52,
                                     execution=cfg.get('execution'))
    curve.to_csv(out / 'long_only_curve.csv', index=False)
    net = long['net']
    print(f'global validation book: ann {net["annualized_return"]*100:.1f}%  '
          f'Sharpe {net["sharpe"]:.3f}  maxDD {net["max_drawdown"]*100:.1f}%  '
          f'turnover {long["mean_turnover"]:.3f}  weeks {len(curve)}')
    print('wrote', out)


if __name__ == '__main__':
    main()
