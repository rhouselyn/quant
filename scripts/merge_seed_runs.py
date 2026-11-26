"""Cross-seed score-space ensemble.

Loads the dashboard-ready ensemble runs of two or more seeds (each already a
best+/-1 epoch z-score ensemble), re-z-scores every run's test scores
cross-sectionally per date, and averages them with equal weight.  The merged
run is written as a new dashboard-discoverable experiment; the printed table
compares each parent against the merge on the same test window.

Usage:  python scripts/merge_seed_runs.py <out_name> <run1> <run2> [more...]
Writes  outputs/<out_name>/  (predictions, config, metrics, long_only_curve)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.engine import backtest
from quant_mvp.hierarchy_engine import write_json
from quant_mvp.long_only import long_only_backtest


def per_date_rank_ic(pred: pd.DataFrame) -> pd.Series:
    ics = {}
    for date, group in pred.groupby('date'):
        valid = group.dropna(subset=['realized_return'])
        ics[date] = float(valid.score.corr(valid.realized_return, method='spearman')) if len(valid) > 2 else np.nan
    return pd.Series(ics)


def row(tag: str, pred: pd.DataFrame, long: dict) -> str:
    ic = per_date_rank_ic(pred)
    net = long['net']
    return (f"{tag:<26} RankIC {ic.mean():.4f}  净年化 {net['annualized_return']*100:6.2f}%  "
            f"净Sharpe {net['sharpe']:.3f}  回撤 {net['max_drawdown']*100:7.2f}%  "
            f"总收益 {net['total_return']*100:7.1f}%  换手 {long.get('mean_turnover', float('nan')):.2f}")


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    out_name, parents = sys.argv[1], sys.argv[2:]
    root = Path('outputs')
    frames = []
    cfg = None
    for name in parents:
        p = root / name
        pred = pd.read_parquet(p / 'predictions.parquet')
        cfg = cfg or yaml.safe_load((p / 'config.yaml').read_text(encoding='utf-8'))
        z = pred.groupby('date').score.transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
        frames.append(pd.DataFrame({'date': pred.date, 'symbol': pred.symbol, 'z': z}))
        print(row(f'{name} (parent)', pred, long_only_backtest(
            pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)[1]))

    merged = frames[0].rename(columns={'z': 'z0'})
    for i, f in enumerate(frames[1:], start=1):
        merged = merged.merge(f.rename(columns={'z': f'z{i}'}), on=['date', 'symbol'], how='inner')
    zs = [c for c in merged.columns if c.startswith('z')]
    # Some (date, symbol) rows lack scores in every epoch of every seed
    # (insufficient history); mean(axis=1) skips NaN, so rows scored by at
    # least one parent still get a score, matching the parents' coverage.
    print(f"rows scored by >=1 parent: {merged[zs].notna().any(axis=1).mean():.4f}")
    first = pd.read_parquet(root / parents[0] / 'predictions.parquet')
    key = first[['date', 'symbol', 'realized_return']]
    merged = merged.merge(key, on=['date', 'symbol'], how='left')
    merged['score'] = merged[zs].mean(axis=1)
    merged['rank_ic'] = merged['date'].map(per_date_rank_ic(merged))
    ens_pred = merged[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]

    out = root / out_name
    if out.exists():
        raise FileExistsError(f'{out} exists; delete it explicitly to rebuild')
    out.mkdir()
    cfg_out = dict(cfg, cross_seed_parents=list(parents), parent_run=parents[0],
                   cross_seed_rule=f'equal-weight mean of per-date cross-sectional z-scores '
                                   f'from {len(parents)} seed ensembles')
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    ens_pred.to_parquet(out / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(ens_pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    curve.to_csv(out / 'long_only_curve.csv', index=False)
    metrics = backtest(ens_pred, cfg_out, out)
    old = json.loads((root / parents[0] / 'metrics.json').read_text(encoding='utf-8'))
    metrics = {**old, **dict(metrics)}
    metrics.update(long_only=long, status='complete',
                   cross_seed=dict(parents=list(parents), rule=cfg_out['cross_seed_rule']))
    write_json(out / 'metrics.json', metrics)
    print(row(out_name + ' (merged)', ens_pred, long))


if __name__ == '__main__':
    main()
