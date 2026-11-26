"""Zero-training probe: does the score rank within liquidity buckets?

Answers two questions before training any stratified loss:
1. Within-bucket RankIC / top-bottom spread: is there skill inside a bucket?
2. Bucket-allocation frontier: what happens if we force k names per liquidity
   bucket and pick the best within each (raw vs matched vs head liquidity)?
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
ALLOCS = {
    'all_thin':      [20, 0, 0, 0, 0],
    'thin_tilt':     [10, 5, 3, 2, 0],
    'equal':         [4, 4, 4, 4, 4],
    'liquid_tilt':   [2, 3, 4, 5, 6],
    'all_liquid':    [0, 0, 0, 0, 20],
    'barbell_15_5':  [15, 0, 0, 0, 5],
    'barbell_10_10': [10, 0, 0, 0, 10],
    'barbell_5_15':  [5, 0, 0, 0, 15],
    'barbell_12_4_4': [12, 0, 0, 4, 4],
}


def tstat(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def perf(x):
    x = np.asarray(x, dtype=float)
    eq = np.cumprod(1 + x)
    return dict(mean_bps=float(x.mean() * 1e4),
                ann=float(eq[-1] ** (52 / len(x)) - 1),
                sharpe=float(x.mean() / (x.std(ddof=1) + 1e-15) * np.sqrt(52)),
                mdd=float((eq / np.maximum.accumulate(eq) - 1).min()))


def load(run, data_path):
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred = pred.dropna(subset=['score', 'realized_return']).copy()
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(data_path)
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'], how='left')
    m = m.dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)   # 1 = thinnest
    m['dec'] = np.ceil(m.apct * 10).clip(1, 10).astype(int)
    m['cw'] = m.groupby('date').realized_return.transform('mean')
    return m


def within_bucket(m, min_n=20):
    ics, spreads = {}, {}
    weekly_ic = []
    for d, g in m.groupby('date'):
        vals = []
        for q, b in g.groupby('q'):
            if len(b) < min_n:
                continue
            ic = b.score.corr(b.realized_return, method='spearman')
            if np.isfinite(ic):
                ics.setdefault(q, []).append(ic)
                vals.append(ic)
            n = max(1, int(len(b) * .2))
            top = b.nlargest(n, 'score').realized_return.mean()
            bot = b.nsmallest(n, 'score').realized_return.mean()
            spreads.setdefault(q, []).append((top - bot) * 1e4)
        if vals:
            weekly_ic.append(np.mean(vals))
    rows = []
    for q in sorted(ics):
        rows.append(dict(bucket=q, ic_mean=float(np.mean(ics[q])), ic_t=tstat(ics[q]),
                         spread_bps=float(np.mean(spreads[q])),
                         spread_t=tstat(spreads[q]), weeks=len(ics[q])))
    return pd.DataFrame(rows), np.asarray(weekly_ic)


def frontier(m, alloc):
    rows, prev = [], set()
    for d, g in m.groupby('date'):
        picked = []
        for q, k in enumerate(alloc, start=1):
            if k <= 0:
                continue
            b = g[g.q == q]
            if len(b) < k:
                continue
            picked.append(b.nlargest(k, 'score'))
        sel = pd.concat(picked) if picked else pd.DataFrame()
        if len(sel) == 0:
            continue
        names = set(sel.symbol)
        to = (len(names - prev) + len(prev - names)) / max(len(sel), 1) if prev else 1.0
        head = sel.realized_return.mean()
        net = (1 - 10 / 1e4 * to) * (1 + head) - 1
        mix = sel.dec.value_counts(normalize=True).reindex(range(1, 11)).fillna(0)
        bmean = g.groupby('dec').realized_return.mean().reindex(range(1, 11))
        matched = float((bmean * mix).sum()) if bmean.notna().all() else np.nan
        rows.append(dict(date=d, net=net, cw=g.cw.iloc[0], matched=matched,
                         raw_exc=net - g.cw.iloc[0], matched_exc=net - matched,
                         to=to, n=len(sel), apct=sel.apct.mean()))
        prev = names
    r = pd.DataFrame(rows).set_index('date')
    out = perf(r.net)
    out.update(raw_bps=float(r.raw_exc.mean() * 1e4), raw_t=tstat(r.raw_exc),
               matched_bps=float(r.matched_exc.mean() * 1e4),
               matched_t=tstat(r.matched_exc),
               turnover=float(r.to.mean()), head_apct=float(r.apct.mean()),
               weeks=len(r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='merge_abl2000_base_3seed')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--out', default='outputs/bucket_probe')
    args = ap.parse_args()
    m = load(args.run, args.data)
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    tbl, weekly_ic = within_bucket(m)
    print(f'--- {args.run}: within-liquidity-bucket IC (1=thinnest) ---')
    print(tbl.round(3).to_string(index=False))
    print(f'weekly mean within-bucket IC: {weekly_ic.mean():.4f}  t={tstat(weekly_ic):.2f}  n={len(weekly_ic)}')

    rows = []
    for name, alloc in ALLOCS.items():
        r = frontier(m, alloc)
        r.update(alloc=name, weights=str(alloc))
        rows.append(r)
    fr = pd.DataFrame(rows)
    print(f'\n--- bucket-allocation frontier ---')
    print(fr[['alloc', 'weights', 'mean_bps', 'ann', 'sharpe', 'mdd', 'raw_bps', 'raw_t',
              'matched_bps', 'matched_t', 'turnover', 'head_apct']].round(3).to_string(index=False))
    tbl.to_csv(outdir / 'within_bucket.csv', index=False)
    fr.to_csv(outdir / 'frontier.csv', index=False)
    (outdir / 'probe.json').write_text(json.dumps(dict(
        run=args.run, within_bucket=tbl.to_dict('records'),
        weekly_ic_mean=float(weekly_ic.mean()), weekly_ic_t=tstat(weekly_ic),
        frontier=fr.to_dict('records')), indent=1), encoding='utf-8')
    print('\nwrote', outdir)


if __name__ == '__main__':
    main()
