"""Shortability check for the liquid-bucket short book (zero training).

Asks, for each test/validation week: which fraction of the short candidates
(bottom-scored names inside the two most-liquid amount quintiles) are exchange
margin-eligible (可融券), i.e. actually borrowable.  Margin-eligibility lists
are pulled lazily per quarter (SZSE underlying list, SSE detail as fallback)
and cached to data/margin_eligibility/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/margin_eligibility'


def szse_eligible(date_str):
    df = ak.stock_margin_underlying_info_szse(date=date_str)
    code = df['证券代码'].astype(str).str.zfill(6)
    ok_rz = df['融资标的'].astype(str).str.upper().eq('Y')
    ok_rq = df['融券标的'].astype(str).str.upper().eq('Y')
    return set(code[ok_rq]), set(code[ok_rz])


def sse_eligible(date_str):
    df = ak.stock_margin_detail_sse(date=date_str)
    code = df['标的证券代码'].astype(str).str.zfill(6)
    # SSE detail lists margin tradables; treat presence as 融资 eligible,
    # and 融券余量/卖出量 columns exist but eligibility is presence-based.
    return set(code), set(code)


def quarter_ends(dates):
    s = pd.Series(pd.to_datetime(dates))
    q = s.dt.to_period('Q')
    return dict(zip(q.unique(), s.groupby(q).max()))


def load_weekly_universe():
    weekly = pd.read_parquet(
        ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet')
    weekly['date'] = pd.to_datetime(weekly['date'])
    return weekly[['date', 'symbol', 'amount']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='merge_abl2000_base_3seed')
    ap.add_argument('--start', default='2021-01-01')
    ap.add_argument('--end', default='2026-10-31')
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(ROOT / 'outputs' / args.run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = load_weekly_universe()
    m = pred.merge(weekly, on=['date', 'symbol'], how='left').dropna(subset=['amount'])
    m = m[(m.date >= args.start) & (m.date <= args.end)]
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)

    qmap = quarter_ends(m.date.unique())
    elig_cache = {}
    for q, last_day in sorted(qmap.items()):
        f = CACHE / f'{q}.json'
        if f.exists():
            elig_cache[q] = json.loads(f.read_text(encoding='utf-8'))
            continue
        ds = last_day.strftime('%Y%m%d')
        rq, rz = set(), set()
        # SZSE list has explicit 融券标的 flags; SSE needs the per-date detail
        try:
            rq, rz = szse_eligible(ds)
            print(f'{q} SZSE list: rz={len(rz)}')
        except Exception as e:
            print(f'{q} SZSE failed ({type(e).__name__}), trying SSE detail')
            time.sleep(1)
            try:
                sse_rz, _ = sse_eligible(ds)
                rz = sse_rz
                print(f'{q} SSE detail: {len(rz)} codes (incl ETFs)')
            except Exception as e2:
                print(f'{q} SSE also failed: {type(e2).__name__} {str(e2)[:80]}')
        elig_cache[q] = dict(rq=sorted(rq), rz=sorted(rz))
        f.write_text(json.dumps(elig_cache[q]), encoding='utf-8')
        time.sleep(1)

    rows = []
    for d, g in m.groupby('date'):
        q = pd.Timestamp(d).to_period('Q')
        if q not in elig_cache:
            continue
        rz = set(elig_cache[q]['rz'])
        pool = g[g.q.isin([4, 5])]
        if len(pool) < 40:
            continue
        n = 10
        short = pool.nsmallest(n, 'score')
        covered = short.symbol.str.split('.').str[0].isin(rz).mean() if len(rz) else np.nan
        # universe-level reference
        uni_cov = g.symbol.str.split('.').str[0].isin(rz).mean() if len(rz) else np.nan
        rows.append(dict(date=d, short_n=len(short), covered=float(covered),
                         uni_cov=float(uni_cov)))
    r = pd.DataFrame(rows)
    if r.empty:
        raise SystemExit('no eligibility data loaded')
    print(f"weeks {len(r)}  short-leg margin-eligible: mean {r.covered.mean():.3f}  "
          f"min {r.covered.min():.3f}  | universe eligible {r.uni_cov.mean():.3f}")
    # replacement scenario: if a name is not borrowable, skip to the next
    # worst-scored eligible name inside the same pool
    rows2 = []
    for d, g in m.groupby('date'):
        q = pd.Timestamp(d).to_period('Q')
        if q not in elig_cache:
            continue
        rz = set(elig_cache[q]['rz'])
        pool = g[g.q.isin([4, 5])].copy()
        pool['elig'] = pool.symbol.str.split('.').str[0].isin(rz)
        elig_pool = pool[pool.elig]
        if len(elig_pool) < 20:
            continue
        short = elig_pool.nsmallest(10, 'score')
        rows2.append(dict(date=d, ret=short.realized_return.mean(),
                          n=len(short), apct=short.apct.mean()))
    r2 = pd.DataFrame(rows2)
    print(f"eligible-only short book: weeks {len(r2)}  mean {r2.ret.mean()*1e4:.1f}bps  "
          f"headPct {r2.apct.mean():.3f}")
    r.to_csv(CACHE / 'short_coverage_by_week.csv', index=False)
    r2.to_csv(CACHE / 'short_eligible_book.csv', index=False)
    print('wrote', CACHE)


if __name__ == '__main__':
    main()
