"""Priority-5 diagnostic on the current baseline / deployment book.

Part 1: where the Top-20 head sits in the weekly amount distribution.
Part 2: trailing-vol exposure targeting, with the only honest comparison:
        timed book vs a STATIC book of the same average exposure, paired weekly.

No training, no GPU.  Works on any dashboard run with predictions.parquet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
DEFAULT_RUNS = ['merge_abl2000_base_3seed', 'merge_abl2000_base_r2023_5seedw3_val']


def load(run, data_path, top_n=20, cost=10.0):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred = pred.dropna(subset=['score', 'realized_return']).copy()
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(data_path)
    weekly['date'] = pd.to_datetime(weekly['date'])
    weekly = weekly[['date', 'symbol', 'amount']]
    m = pred.merge(weekly, on=['date', 'symbol'], how='left')
    m['rank'] = m.groupby('date').score.rank(ascending=False, method='first')
    m['pct'] = m.groupby('date').amount.rank(pct=True)
    m['cw'] = m.groupby('date').realized_return.transform('mean')
    return m


def book_series(m, top_n=20, cost=10.0):
    rows, prev = [], set()
    for d, g in m[m['rank'] <= top_n].groupby('date'):
        names = set(g.symbol)
        to = (len(names - prev) + len(prev - names)) / top_n if prev else 1.0
        rows.append(dict(date=d, abs_ret=g.realized_return.mean(),
                         excess=g.realized_return.mean() - g.cw.iloc[0], to=to))
        prev = names
    s = pd.DataFrame(rows).sort_values('date').set_index('date')
    s['net_abs'] = s.abs_ret - s.to * cost / 1e4
    s['net_ex'] = s.excess - s.to * cost / 1e4
    s['mkt'] = m.groupby('date').realized_return.mean()
    return s


def perf(r, label, mean_beta=np.nan, cash=np.nan):
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    eq = np.cumprod(1 + r)
    return dict(rule=label, mean_bps=float(r.mean() * 1e4),
                ann_vol=float(sd * np.sqrt(52)),
                ann=float((eq[-1] ** (52 / len(r)) - 1)),
                sharpe=float(r.mean() / sd * np.sqrt(52)),
                mdd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                mean_beta=float(mean_beta), cash=float(cash), weeks=len(r))


def tstat(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--top-n', type=int, default=20)
    ap.add_argument('--cost', type=float, default=10.0)
    ap.add_argument('--out', default='outputs/validation_harness')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for run in args.runs:
        run_dir = ROOT / 'outputs' / run
        if not (run_dir / 'predictions.parquet').exists():
            print(f'--- {run}: no predictions, skip ---')
            continue
        m = load(run, Path(args.data), args.top_n, args.cost)
        head = m[m['rank'] <= args.top_n]
        cap = dict(run=run,
                   head_pct_mean=float(head.pct.mean()),
                   head_pct_median=float(head.pct.median()),
                   head_lt10=float((head.pct < .10).mean()),
                   head_lt25=float((head.pct < .25).mean()),
                   universe_pct_mean=float(m.pct.mean()))
        print(f'--- {run} ---')
        print('head amount percentile: mean %.3f median %.3f  <10%% %.1f%%  <25%% %.1f%%  | universe %.3f'
              % (cap['head_pct_mean'], cap['head_pct_median'], 100 * cap['head_lt10'],
                 100 * cap['head_lt25'], cap['universe_pct_mean']))
        s = book_series(m, args.top_n, args.cost)
        rows = [perf(s.net_abs, 'buy & hold top20')]
        for est, col in [('market', 'mkt'), ('book', 'net_abs')]:
            rv = s[col].rolling(26).std().shift(1)
            for tgt in [0.06, 0.08, 0.10, 0.12]:
                tv = tgt / np.sqrt(52)
                beta = (tv / rv).clip(upper=1.0).fillna(1.0)
                timed = beta * s.net_abs
                static = beta.mean() * s.net_abs
                d = (timed - static).dropna()
                rows.append(perf(timed, f'vol-target {int(tgt*100)}% {est}-vol',
                                 mean_beta=beta.mean(), cash=float((1 - beta).mean())))
                rows[-1].update(static_sharpe=float(static.mean() / static.std(ddof=1) * np.sqrt(52)),
                                diff_bps=float(d.mean() * 1e4), diff_t=tstat(d),
                                diff_win=float((d > 0).mean()), static_ann=float(
                                    (np.cumprod(1 + static)[-1] ** (52 / len(static)) - 1)))
        df = pd.DataFrame(rows)
        df['run'] = run
        print(df[['rule', 'mean_bps', 'ann', 'sharpe', 'static_sharpe', 'diff_bps',
                  'diff_t', 'diff_win', 'mean_beta', 'mdd', 'weeks']].round(3).to_string(index=False))
        all_rows.append(df)
        (out / f'vol_targeting_{run}.csv').write_text(df.to_csv(index=False), encoding='utf-8')
        (out / f'capacity_{run}.json').write_text(json.dumps(cap, indent=1), encoding='utf-8')
    if all_rows:
        pd.concat(all_rows).to_csv(out / 'vol_targeting_all.csv', index=False)
        print('\nwrote', out)


if __name__ == '__main__':
    main()
