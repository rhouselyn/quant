"""Train the allval2021 arm: 2004->2020 train, 2021-now ALL validation, no test.

The engine normally dumps per-epoch TEST scores and builds the ens3 from them.
With an empty test section (valid_end == cache end) those dumps are empty, so
this runner calls train(..., defer_test=True), takes per-epoch VALIDATION
scores from val_scores.parquet, and builds each seed's argmax+/-1 ens3 on the
2021-now window.  The three ens3 books are then fused cross-seed (per-date
cross-sectional z, equal weight), matching merge_seed_runs.py.

Writes dashboard/compare-app discoverable dirs:
  outputs/<run>{,_s43,_s44}_ens3/
  outputs/merge_monopen_d128h4_allval2021_3seed/

The 2021+ window is the arm's VALIDATION/selection window, not a test set;
metrics.json records that explicitly.

Idempotent: finished trainings/ens3/merges are skipped.

Usage: python scripts/queue_allval2021.py [--seed 42|43|44]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.hierarchy_engine import train, write_json
from quant_mvp.long_only import long_only_backtest

BASE = 'real_hierarchical_580_monopen_attnenc_d128h4_allval2021'
CONFIG = 'configs/hierarchical_580_monopen_attnenc_d128h4_allval2021.yaml'
MERGE = 'merge_monopen_d128h4_allval2021_3seed'
SEEDS = (42, 43, 44)
TOP_N, COST = 20, 10.


def window_for(best, n):
    if best >= n:
        return list(range(n - 2, n + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n)})


def run_name(seed):
    return BASE if seed == 42 else f'{BASE}_s{seed}'


def per_date_rank_ic(pred):
    v = pred.dropna(subset=['realized_return'])
    ics = {}
    for date, g in v.groupby('date'):
        ics[date] = (float(g.score.corr(g.realized_return, method='spearman'))
                     if len(g) > 2 else np.nan)
    return pd.Series(ics)


def build_ens(scores, epochs):
    sel = scores[scores.epoch.isin(epochs)].copy()
    sel['z'] = sel.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = sel.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', 'mean'), realized_return=('realized_return', 'first'))
    ens['rank_ic'] = ens['date'].map(per_date_rank_ic(ens))
    return ens[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]


def complete(name):
    p = ROOT / 'outputs' / name / 'metrics.json'
    try:
        return p.exists() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'complete'
    except Exception:
        return False


def build_seed_ens(seed):
    run = run_name(seed)
    out = ROOT / 'outputs' / run
    ens_dir = ROOT / 'outputs' / f'{run}_ens3'
    tm = pd.read_csv(out / 'training_metrics.csv')
    best = int(tm.loc[tm.val_long_net_sharpe.idxmax(), 'epoch'])
    window = window_for(best, int(tm.epoch.max()))
    val = pd.read_parquet(out / 'val_scores.parquet')
    ens = build_ens(val, window)

    cfg = yaml.safe_load((out / 'config.yaml').read_text(encoding='utf-8'))
    cfg_out = dict(cfg, parent_run=run, ensemble_window=window, ensemble_rule='best val epoch +/-1 '
                   '(argmax val long_net_sharpe over the 2021-2026 selection window, '
                   'cross-sectional z per epoch per date, equal weight)',
                   evaluation_section='validation 2021-01-08..2026-10-16 (selection window, NOT a test set)')
    if ens_dir.exists():
        import shutil
        shutil.rmtree(ens_dir)
    ens_dir.mkdir()
    (ens_dir / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    ens.to_parquet(ens_dir / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(ens, TOP_N, COST, 52, execution='monday_open')
    curve.to_csv(ens_dir / 'long_only_curve.csv', index=False)
    metrics = dict(status='complete', parent_run=run, ensemble=dict(window=window, best_epoch=best),
                   long_only=long, selection_window=dict(
                       start=str(pd.Timestamp(ens.date.min()).date()),
                       end=str(pd.Timestamp(ens.date.max()).date()),
                       weeks=int(ens.date.nunique()),
                       warning='validation/selection window; readings are not out-of-sample evidence'))
    write_json(ens_dir / 'metrics.json', metrics)
    print(f'[ens3] {ens_dir.name}: best {best} window {window} '
          f'{ens.date.nunique()} weeks, rebal Sharpe {long["net"]["sharpe"]:.3f}', flush=True)
    return ens_dir.name


def build_merge(ens_names):
    root = ROOT / 'outputs'
    frames, key = [], None
    for name in ens_names:
        pred = pd.read_parquet(root / name / 'predictions.parquet')
        z = pred.groupby('date').score.transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
        frames.append(pd.DataFrame({'date': pred.date, 'symbol': pred.symbol,
                                    f'z_{name}': z}))
        key = pred[['date', 'symbol', 'realized_return']] if key is None else key
    m = frames[0]
    for f in frames[1:]:
        m = m.merge(f, on=['date', 'symbol'], how='inner')
    zs = [c for c in m.columns if c.startswith('z_')]
    m = m.merge(key, on=['date', 'symbol'], how='left')
    m['score'] = m[zs].mean(axis=1)
    m['rank_ic'] = m['date'].map(per_date_rank_ic(m))
    pred = m[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]

    out = root / MERGE
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir()
    cfg = yaml.safe_load((root / ens_names[0] / 'config.yaml').read_text(encoding='utf-8'))
    cfg_out = dict(cfg, cross_seed_parents=list(ens_names), parent_run=ens_names[0],
                   cross_seed_rule=f'equal-weight mean of per-date cross-sectional z-scores from '
                                   f'{len(ens_names)} seed ensembles',
                   evaluation_section='validation 2021-01-08..2026-10-16 (selection window, NOT a test set)')
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    pred.to_parquet(out / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(pred, TOP_N, COST, 52, execution='monday_open')
    curve.to_csv(out / 'long_only_curve.csv', index=False)
    write_json(out / 'metrics.json', dict(status='complete', cross_seed=list(ens_names),
                                          long_only=long, selection_window=dict(
                                              start=str(pd.Timestamp(pred.date.min()).date()),
                                              end=str(pd.Timestamp(pred.date.max()).date()),
                                              weeks=int(pred.date.nunique()),
                                              warning='validation/selection window; '
                                                      'readings are not out-of-sample evidence')))
    print(f'[merge] {MERGE}: RankIC {pred.rank_ic.mean():.4f} '
          f'net_ann {long["net"]["annualized_return"]*100:.2f}% '
          f'Sharpe {long["net"]["sharpe"]:.3f} turnover {long["mean_turnover"]:.3f}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, choices=SEEDS)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / CONFIG).read_text(encoding='utf-8'))
    seeds = (args.seed,) if args.seed else SEEDS
    ens_names = []
    for seed in seeds:
        cfg_seed = dict(cfg, seed=seed)
        run = run_name(seed)
        out = ROOT / 'outputs' / run
        if out.exists() and (out / 'training_metrics.csv').exists() \
                and (out / 'metrics.json').exists() \
                and json.loads((out / 'metrics.json').read_text(encoding='utf-8')).get('status') == 'validation_complete':
            print(f'[skip] {run}: training exists', flush=True)
        else:
            print(f'[train] {run} (seed {seed})', flush=True)
            train(cfg_seed, out, defer_test=True)
        ens_name = build_seed_ens(seed)
        ens_names.append(ens_name)
    if not args.seed:
        build_merge(ens_names)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
