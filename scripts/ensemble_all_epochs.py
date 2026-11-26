"""Equal-weight / weighted epoch-window score ensembles.

Two rules over the per-epoch dumped test scores (``epoch_scores.parquet``):

* all epochs equal weight — no epoch choice at all, executable ex ante:
  ``python scripts/ensemble_all_epochs.py <run>``
* explicit window + weights, e.g. centre-weighted best+/-1:
  ``python scripts/ensemble_all_epochs.py <run> --window 3,4,5 --weights 1,2,1``

Each epoch's scores are cross-sectionally z-scored per date, then combined
with the given weights (weights are normalised; equal when omitted).  The
result is written to ``outputs/<run>_ens<k>w`` (dashboard-discoverable) and
compared against the single best epoch.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.engine import backtest  # noqa: E402
from quant_mvp.hierarchy_engine import write_json  # noqa: E402
from quant_mvp.long_only import long_only_backtest  # noqa: E402


def per_date_rank_ic(pred):
    ics = {}
    for date, group in pred.groupby('date'):
        valid = group.dropna(subset=['realized_return'])
        ics[date] = float(valid.score.corr(valid.realized_return, method='spearman')) if len(valid) > 2 else float('nan')
    return pd.Series(ics)


def fuse(scores, window, weights):
    selected = scores[scores.epoch.isin(window)].copy()
    selected['w'] = selected.epoch.map(dict(zip(window, weights)))
    selected['z'] = selected.groupby(['epoch', 'date']).score.transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-12))
    ens = selected.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', lambda s: (s * selected.loc[s.index, 'w']).sum() / selected.loc[s.index, 'w'].sum()),
        realized_return=('realized_return', 'first'))
    return ens[['date', 'symbol', 'score', 'realized_return']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--window', default=None, help='comma epochs, e.g. 3,4,5; default all')
    ap.add_argument('--weights', default=None, help='comma weights, e.g. 1,2,1; default equal')
    ap.add_argument('--tag', default=None, help='output suffix; default ens<k>[w]')
    args = ap.parse_args()
    out = Path('outputs') / args.run
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    scores = pd.read_parquet(out / 'epoch_scores.parquet')
    if args.window:
        window = [int(x) for x in args.window.split(',')]
        weights = [float(x) for x in args.weights.split(',')] if args.weights else [1.] * len(window)
        assert len(weights) == len(window)
        tag = args.tag or f"ens{len(window)}{'w' if args.weights else ''}"
    else:
        window = [int(e) for e in sorted(scores.epoch.unique())]
        weights = [1.] * len(window)
        tag = args.tag or f'ens{len(window)}'
    ens = fuse(scores, window, weights)
    ens['rank_ic'] = ens['date'].map(per_date_rank_ic(ens))
    ens_pred = ens[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]

    ens_dir = Path('outputs') / f'{args.run}_{tag}'
    if ens_dir.exists():
        raise FileExistsError(f'{ens_dir} exists; delete it explicitly to rebuild')
    ens_dir.mkdir()
    shutil.copy2(out / 'training_metrics.csv', ens_dir / 'training_metrics.csv')
    shutil.copy2(out / 'config.yaml', ens_dir / 'config.yaml')
    rule = dict(window=window, weights={int(e): float(w) for e, w in zip(window, weights)},
                fusion='per-epoch cross-sectional z-score, weighted average')
    with open(ens_dir / 'config.yaml', 'a', encoding='utf-8') as f:
        f.write('\n# appended by ensemble_all_epochs.py\n'
                + yaml.safe_dump(dict(parent_run=args.run, ensemble=rule), sort_keys=False))
    ens_pred.to_parquet(ens_dir / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(ens_pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    curve.to_csv(ens_dir / 'long_only_curve.csv', index=False)
    metrics = backtest(ens_pred, cfg, ens_dir)
    old = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    metrics = {**old, **dict(metrics)}
    metrics.update(long_only=long, status='complete', ensemble=rule)
    write_json(ens_dir / 'metrics.json', metrics)

    best = int(pd.read_csv(out / 'training_metrics.csv').val_long_net_sharpe.idxmax()) + 1
    single = scores[scores.epoch == best]
    net = long['net']
    sic = float(per_date_rank_ic(single).mean())
    print(f'{tag}: IC {float(ens.drop_duplicates("date").rank_ic.mean()):.4f}  '
          f"net_ann {net['annualized_return']:.1%}  sharpe {net['sharpe']:.3f}  "
          f"maxdd {net['max_drawdown']:.1%}  turnover {lo_turnover(long):.3f}")
    print(f'single_best(E{best}): IC {sic:.4f}  (reference)')


def lo_turnover(long_dict):
    return long_dict.get('mean_turnover', float('nan'))


if __name__ == '__main__':
    main()
