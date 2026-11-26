"""Buffer grid for the margin-eligible short book.

Question: after restricting the short pool to margin-eligible names, does the
hold-while-ranked buffer (bottom-K pool) still help, and at which K?

Pools (all formed weekly, decision-date info only):
  liquid_ideal : amount quintiles 4-5, no eligibility filter (reference)
  liquid_elig  : quintiles 4-5 AND margin-eligible
  q35_elig     : quintiles 3-5 AND margin-eligible
  all_elig     : whole universe AND margin-eligible

K grid: 10 (no buffer) ... 300.  target_n=10 everywhere, official
hold_short_target_backtest accounting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import (hold_short_target_backtest,  # noqa: E402
                                 performance, prepare_groups)

DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
KS = [10, 30, 50, 100, 150, 200, 300]


def eligibility():
    el = {}
    for f in (ROOT / 'data/margin_eligibility').glob('*Q*.json'):
        el[f.stem] = set(json.loads(f.read_text(encoding='utf-8'))['rz'])
    return el


def load(run):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(DATA)
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'],
                   how='left').dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    m['code'] = m.symbol.str.split('.').str[0]
    m['elig'] = [c in el.get(str(pd.Timestamp(d).to_period('Q')), set())
                 for c, d in zip(m.code, m.date)]
    return m


def grid(m, el):
    pools = {
        'liquid_ideal': m[m.q.isin([4, 5])],
        'liquid_elig': m[m.q.isin([4, 5]) & m.elig],
        'q35_elig': m[m.q.isin([3, 4, 5]) & m.elig],
        'all_elig': m[m.elig],
    }
    rows = []
    for pname, pool in pools.items():
        sizes = pool.groupby('date').size()
        cov = pool.groupby('date').elig.mean() if 'elig' in pool else None
        for K in KS:
            df = pool[['date', 'symbol', 'score', 'realized_return']]
            if len(sizes) < 40 or sizes.min() < max(K // 2, 15):
                rows.append(dict(pool=pname, K=K, weeks=0, note='pool too small'))
                continue
            curve, met = hold_short_target_backtest(
                df, 10, K, 10.0, groups=prepare_groups(df))
            p = met['net']
            rows.append(dict(pool=pname, K=K, ann=round(p['annualized_return'], 3),
                             sharpe=round(p['sharpe'], 3), mdd=round(p['max_drawdown'], 3),
                             to=round(met['mean_turnover'], 3),
                             weeks=met['periods'],
                             pool_min=int(sizes.min()), pool_med=int(sizes.median())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['abl2000_base_3seed_val',
                                                  'merge_abl2000_base_3seed'])
    args = ap.parse_args()
    global el
    el = eligibility()
    out = {}
    for run in args.runs:
        m = load(run)
        tbl = grid(m, el)
        print(f'\n=== {run} ===')
        print(tbl.to_string(index=False))
        out[run] = tbl.to_dict('records')
    (ROOT / 'outputs/short_buffer_grid.json').write_text(
        json.dumps(out, indent=1), encoding='utf-8')
    print('\nwrote outputs/short_buffer_grid.json')


if __name__ == '__main__':
    main()
