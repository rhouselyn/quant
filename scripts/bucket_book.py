"""Zero-training bucket-allocation book.

Select top-k names inside each liquidity quintile (1 = thinnest), then hand the
selected 20 to the existing long-only backtest by giving them a high synthetic
score.  This is a portfolio-construction rule, not a model change.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import long_only_backtest  # noqa: E402

DEFAULT_DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
ALLOCS = {
    'all_thin':      [20, 0, 0, 0, 0],
    'barbell_15_5':  [15, 0, 0, 0, 5],
    'barbell_10_10': [10, 0, 0, 0, 10],
    'all_liquid':    [0, 0, 0, 0, 20],
}


def load(run, data_path):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(data_path)
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'], how='left')
    m = m.dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    m['dec'] = np.ceil(m.apct * 10).clip(1, 10).astype(int)
    m['cw'] = m.groupby('date').realized_return.transform('mean')
    return m


def select(m, alloc):
    keys = []
    for d, g in m.groupby('date'):
        picked = []
        for q, k in enumerate(alloc, start=1):
            if k <= 0:
                continue
            b = g[g.q == q].dropna(subset=['score'])
            picked.append(b.nlargest(min(k, len(b)), 'score'))
        sel = pd.concat(picked) if picked else pd.DataFrame()
        if len(sel) < 20:
            rest = g.drop(sel.index, errors='ignore').nlargest(20 - len(sel), 'score')
            sel = pd.concat([sel, rest])
        sel = sel.head(20)
        keys.extend(zip(sel.date, sel.symbol))
    return set(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='merge_abl2000_base_3seed')
    ap.add_argument('--alloc', default='barbell_15_5', choices=sorted(ALLOCS))
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    alloc = ALLOCS[args.alloc]
    out_name = args.out or f'bucket_book_{args.alloc}'
    m = load(args.run, args.data)
    keys = select(m, alloc)
    m['selected'] = [(d, s) in keys for d, s in zip(m.date, m.symbol)]
    # Synthetic scores: selected first, original score as tie-breaker; the
    # backtest picks exactly the selected 20 (equal weight).
    m['score'] = np.where(m.selected, 1e6 + m.score, -1e6 + m.score)
    pred = m[['date', 'symbol', 'score', 'realized_return']].copy()
    pred['rank_ic'] = 0.0
    out = ROOT / 'outputs' / out_name
    if out.exists():
        raise FileExistsError(f'{out} exists')
    out.mkdir()
    cfg = yaml.safe_load((ROOT / 'outputs' / args.run / 'config.yaml').read_text(
        encoding='utf-8'))
    cfg_out = dict(cfg, parent_run=args.run, bucket_alloc=args.alloc,
                   bucket_weights=alloc,
                   note='zero-training liquidity-quintile top-k selection')
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    pred.to_parquet(out / 'predictions.parquet', index=False)
    curve, long = long_only_backtest(pred, 20, 10.0, 52,
                                     execution=cfg.get('execution'))
    curve.to_csv(out / 'long_only_curve.csv', index=False)
    net = long['net']
    sel = m[m.selected]
    matched_rows = []
    prev = set()
    for d, g in m.groupby('date'):
        s = g[g.selected]
        mix = s.dec.value_counts(normalize=True).reindex(range(1, 11)).fillna(0)
        bmean = g.groupby('dec').realized_return.mean().reindex(range(1, 11))
        if bmean.notna().all():
            matched_rows.append(dict(date=d, matched=float((bmean * mix).sum()),
                                     head=s.realized_return.mean(), n=len(s),
                                     apct=s.apct.mean()))
    mt = pd.DataFrame(matched_rows).set_index('date')
    cost = 10 / 1e4
    net_ret = (1 - curve.set_index('date').long_turnover * cost) * (1 + mt['head']) - 1
    matched_exc = net_ret - mt['matched']
    res = dict(run=args.run, alloc=args.alloc, weights=alloc,
               net_ann=float(net['annualized_return']), sharpe=float(net['sharpe']),
               maxdd=float(net['max_drawdown']),
               turnover=float(curve.long_turnover.mean()),
               excess_bps=float((curve.long_net_return - curve.benchmark_net_return).mean() * 1e4),
               matched_bps=float(matched_exc.mean() * 1e4),
               matched_t=float(matched_exc.mean() / (matched_exc.std(ddof=1) /
                                                      np.sqrt(len(matched_exc)))),
               head_apct=float(sel.apct.mean()), weeks=int(len(curve)))
    (out / 'metrics.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
