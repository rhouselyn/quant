"""Fetch quarterly margin-eligibility lists (融券标的) into data/margin_eligibility.

One JSON per quarter: {rq: [...], rz: [...], meta: {...}} where rz = margin-
short (融券) eligible codes, merged across BOTH exchanges:
  * SZSE underlying table  — authoritative 融券标的 flags;
  * SSE credit-detail list — presence-based proxy (akshare has no SSE
    underlying endpoint; membership ≈ 融资标的 and 融券标的 ⊆ it, so SSE
    entries may overstate short eligibility; recorded in meta).
Historical note: versions before 2026-11-05 returned after the first exchange
succeeded, so every cached quarter was SZSE-only.  Regenerated in full on
2026-11-05; see ledger §21.9.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/margin_eligibility'


def quarter_last_days(year, q, n=6):
    end = pd.Period(f'{year}Q{q}').end_time.normalize()
    return [(end - pd.Timedelta(days=i)).strftime('%Y%m%d') for i in range(n)]


def fetch_szse(days):
    """(rq, rz) sets from the SZSE underlying table; None if unavailable."""
    for ds in days:
        try:
            df = ak.stock_margin_underlying_info_szse(date=ds)
            code = df['证券代码'].astype(str).str.zfill(6)
            keep = code.str.startswith(('00', '30'))
            flag = df['融券标的'].astype(str).str.upper().eq('Y') \
                if '融券标的' in df else pd.Series(True, index=df.index)
            rz = set(code[keep & flag])
            if len(rz) > 100:
                rq_col = df['融资标的'].astype(str).str.upper().eq('Y') \
                    if '融资标的' in df else pd.Series(True, index=df.index)
                rq = set(code[keep & rq_col])
                return rq, rz, ds
        except Exception as e:
            print(f'  szse {ds} failed: {type(e).__name__} {str(e)[:60]}')
        time.sleep(1)
    return None


def fetch_sse(days):
    """stock-presence proxy set from the SSE credit-trading detail."""
    for ds in days:
        try:
            df = ak.stock_margin_detail_sse(date=ds)
            code = df['标的证券代码'].astype(str).str.zfill(6)
            stocks = set(code[code.str.startswith(('6', '0', '3'))])
            if len(stocks) > 300:
                return stocks, ds
        except Exception as e:
            print(f'  sse {ds} failed: {type(e).__name__} {str(e)[:60]}')
        time.sleep(1)
    return None


def fetch_quarter(year, q, force=False):
    f = CACHE / f'{year}Q{q}.json'
    if f.exists() and not force:
        old = json.loads(f.read_text(encoding='utf-8'))
        meta = old.get('meta') or {}
        if len(old.get('rz', [])) > 100 and meta.get('sse_date'):
            return 'cached'
    days = quarter_last_days(year, q)
    if pd.Period(f'{year}Q{q}') >= pd.Period(pd.Timestamp.today(), freq='Q'):
        # current quarter: quarter-end dates are in the future, use recent days
        today = pd.Timestamp.today().normalize()
        days = [(today - pd.Timedelta(days=i)).strftime('%Y%m%d')
                for i in range(10)] + days
    szse = fetch_szse(days)
    sse = fetch_sse(days)
    if not szse and not sse:
        return 'FAILED'
    rq, rz = set(), set()
    meta = {}
    if szse:
        rq |= szse[0]
        rz |= szse[1]
        meta.update(szse_date=szse[2], szse_n=len(szse[1]))
    if sse:
        rq |= sse[0]
        rz |= sse[0]
        meta.update(sse_date=sse[1], sse_n=len(sse[0]),
                    sse_note='presence proxy, 融资标的口径')
    f.write_text(json.dumps({'rq': sorted(rq), 'rz': sorted(rz), 'meta': meta}),
                 encoding='utf-8')
    return (f'szse={meta.get("szse_n", 0)} sse={meta.get("sse_n", 0)} '
            f'rz={len(rz)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2018Q1')
    ap.add_argument('--end', default='2026Q4')
    ap.add_argument('--force', action='store_true',
                    help='refetch even when a merged file exists')
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    p = pd.Period(args.start)
    end = pd.Period(args.end)
    while p <= end:
        year, q = p.year, p.quarter
        print(f'{year}Q{q}: {fetch_quarter(year, q, force=args.force)}',
              flush=True)
        p += 1


if __name__ == '__main__':
    main()
