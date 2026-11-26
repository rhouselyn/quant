"""Build liquidity-constrained books on top of an existing dashboard run.

Zero-training.  Reuses the official backtests (long_only_backtest /
hold_short_target_backtest) so numbers are comparable with the ledger.

Arms (per run):
  long_global   : plain Top-20 rebalance (reference, same as metrics.json)
  long_barbell  : Top-20 restricted to 15 thinnest-quintile + 5 most-liquid
  long_liquid   : Top-20 restricted to the two most-liquid quintiles
  short_global  : buffered short Bottom-10/100 (reference)
  short_liquid  : buffered short restricted to the two most-liquid quintiles
  ls_liquid     : 50/50 long_liquid + short_liquid (both dollar-neutral halves)

Liquidity buckets are formed weekly on the decision-date amount distribution
(quintile 1 = thinnest, 5 = most liquid), so there is no look-ahead.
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
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import (hold_short_target_backtest,  # noqa: E402
                                 long_only_backtest, prepare_groups,
                                 performance)

DEFAULT_DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'


def load_liquidity(run, data_path):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(data_path)
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'], how='left')
    m = m.dropna(subset=['amount']).copy()
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    return m


def head_percentile(m, keep_mask, target_n=20):
    rows = []
    for d, g in m[keep_mask].groupby('date'):
        sel = g.nlargest(target_n, 'score')
        if len(sel):
            rows.append(sel.apct.mean())
    return float(np.mean(rows)) if rows else float('nan')


def rebalance_book(m, keep_mask, target_n=20, cost_bps=10., execution=None):
    """Weekly-rebalance Top-N restricted to kept (date,symbol) pairs."""
    pred = m[keep_mask][['date', 'symbol', 'score', 'realized_return']].copy()
    if 'tradable' in m.columns:
        pred['tradable'] = m.loc[pred.index, 'tradable'].fillna(False).astype(bool)
    curve, metrics = long_only_backtest(pred, target_n, cost_bps, 52,
                                        execution=execution)
    return pred, curve, metrics


def buffered_short(m, keep_mask, target_n=10, top_k=100, cost_bps=10.):
    pred = m[keep_mask][['date', 'symbol', 'score', 'realized_return']].copy()
    groups = prepare_groups(pred)
    curve, metrics = hold_short_target_backtest(pred, target_n, top_k, cost_bps,
                                                groups=groups)
    return curve, metrics


def perf_curve(r, weeks=52):
    return performance(r, weeks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='merge_abl2000_base_3seed')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--cost', type=float, default=10.0)
    ap.add_argument('--suffix', default=None, help='output dir suffix; default <run>_buckets')
    args = ap.parse_args()
    m = load_liquidity(args.run, args.data)
    cfg_path = ROOT / 'outputs' / args.run / 'config.yaml'
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}
    execution = cfg.get('execution')
    in_universe = m.q.isin([1, 2, 3, 4, 5])
    masks = {
        'long_global':  in_universe,
        'long_barbell': m.q.isin([1, 5]),
        'long_liquid':  m.q.isin([4, 5]),
        'short_global': in_universe,
        'short_liquid': m.q.isin([4, 5]),
    }
    out = ROOT / 'outputs' / (args.suffix or f'{args.run}_buckets')
    if out.exists():
        raise FileExistsError(f'{out} exists')
    out.mkdir()
    results, curves = {}, {}
    for name, mask in masks.items():
        if name.startswith('long'):
            pred, curve, metrics = rebalance_book(m, mask, 20, args.cost, execution)
            curves[name] = curve[['date', 'long_net_return']]
        else:
            curve, metrics = buffered_short(m, mask, 10, 100, args.cost)
            curves[name] = curve[['date', 'short_net_return']]
        results[name] = dict(
            ann=float(metrics['net']['annualized_return']),
            sharpe=float(metrics['net']['sharpe']),
            mdd=float(metrics['net']['max_drawdown']),
            turnover=float(metrics['mean_turnover']),
            weeks=int(metrics['periods']),
            head_apct=head_percentile(m, mask))
        print(f"{name:14s} ann {results[name]['ann']*100:6.1f}%  Sharpe {results[name]['sharpe']:6.3f}  "
              f"maxDD {results[name]['mdd']*100:6.1f}%  to {results[name]['turnover']:.2f}  "
              f"headPct {results[name]['head_apct']:.3f}")

    # combined long-short books: 50/50 by weekly return, matched on common dates
    def combine(long_name, short_name):
        a = curves[long_name].rename(columns={'long_net_return': 'r'})
        b = curves[short_name].rename(columns={'short_net_return': 'r'})
        j = a.merge(b, on='date', suffixes=('_l', '_s'))
        j['ls'] = (j.r_l + j.r_s) / 2
        return perf_curve(j.ls), len(j)
    for name, (ln, sn) in {'ls_liquid': ('long_liquid', 'short_liquid'),
                           'ls_mixed': ('long_global', 'short_liquid')}.items():
        p, n = combine(ln, sn)
        results[name] = dict(ann=p['annualized_return'], sharpe=p['sharpe'],
                             mdd=p['max_drawdown'], weeks=n,
                             head_apct=(results[ln]['head_apct'] +
                                        results[sn]['head_apct']) / 2)
        print(f"{name:14s} ann {p['annualized_return']*100:6.1f}%  Sharpe {p['sharpe']:6.3f}  "
              f"maxDD {p['max_drawdown']*100:6.1f}%  weeks {n}")

    (out / 'bucket_books.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    shutil.copy2(cfg_path, out / 'config.yaml') if cfg_path.exists() else None
    print('wrote', out)


if __name__ == '__main__':
    main()
