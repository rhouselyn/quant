"""Patch recent days into raw_2004 files without refetching full history.

``extend_raw_2004.py`` refetches each symbol's whole 2003..cutoff window to
keep adjustment bases uniform, but yahoo throttles those heavy requests.
This script fetches only ``--window`` recent days per stale symbol and merges
the missing tail into the stored file:

- seam check: on overlap days, ``stored_close / fetched_close`` must be
  constant (within 1e-4).  Ratio ~1 -> plain append; a clean constant ratio
  means an ex-dividend happened between the two fetches, and the new rows'
  OHLC are rescaled to the stored basis (daily log-returns are identical
  either way; volume is never adjusted).
- amount is recomputed as merged_close * volume, same as data.py.

Run after a throttled extend:  python scripts/patch_raw_recent.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.data import _yahoo_one

OUT = Path('data/sw_file_20/raw_2004')


def fetch_recent(symbol: str, start: str, end: str):
    d = _yahoo_one(symbol, start, end)
    if d is not None and not d.empty:
        return d
    # query2 fallback with the same adjustment convention as _yahoo_one.
    p1, p2 = int(pd.Timestamp(start, tz='UTC').timestamp()), int(pd.Timestamp(end, tz='UTC').timestamp())
    url = (f'https://query2.finance.yahoo.com/v8/finance/chart/{symbol}'
           f'?period1={p1}&period2={p2}&interval=1d&events=history')
    for attempt in range(3):
        try:
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
            r.raise_for_status()
            res = (r.json().get('chart') or {}).get('result') or []
            if not res:
                return None
            res = res[0]
            ts = res.get('timestamp') or []
            q = ((res.get('indicators') or {}).get('quote') or [{}])[0]
            adj = ((res.get('indicators') or {}).get('adjclose') or [{}])[0].get('adjclose')
            if not ts or not q.get('close'):
                return None
            close = np.asarray(q.get('close'), dtype=float)
            factor = np.ones_like(close)
            if adj is not None:
                av = np.asarray(adj, dtype=float)
                factor = np.divide(av, close, out=np.ones_like(av),
                                   where=np.isfinite(close) & (np.abs(close) > 1e-12))
            d = pd.DataFrame(dict(
                date=pd.to_datetime(ts, unit='s').tz_localize(None).normalize(), symbol=symbol,
                open=np.asarray(q.get('open'), dtype=float) * factor,
                high=np.asarray(q.get('high'), dtype=float) * factor,
                low=np.asarray(q.get('low'), dtype=float) * factor,
                close=close * factor,
                volume=np.asarray(q.get('volume'), dtype=float)))
            d['amount'] = d.close * d.volume
            return d
        except Exception:
            time.sleep(5 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--through', default='2026-10-23', help='required last complete trading day')
    ap.add_argument('--start', default='2026-10-08', help='fetch window start (needs overlap days)')
    ap.add_argument('--end', default='2026-10-24', help='fetch window end')
    args = ap.parse_args()
    cutoff = pd.Timestamp(args.through)

    short = [p for p in sorted(OUT.glob('*.parquet'))
             if pd.to_datetime(pd.read_parquet(p, columns=['date']).date).max() < cutoff]
    print(f'{len(short)} stale symbols (before {args.through})')
    failed = []
    for i, path in enumerate(short, 1):
        sym = path.stem
        stored = pd.read_parquet(path)
        fetched = fetch_recent(sym, args.start, args.end)
        if fetched is None or fetched.empty:
            failed.append(sym)
            print(f'{i}/{len(short)} {sym} FAIL (no data)', flush=True)
            continue
        fetched = fetched[pd.to_datetime(fetched.date) <= cutoff]
        overlap = stored.merge(fetched, on='date', suffixes=('_s', '_f'))
        ratio, note = 1.0, 'no overlap -> blind append (adj basis unchecked)'
        if len(overlap):
            ratios = overlap.close_s / overlap.close_f
            spread = ratios.max() - ratios.min()
            if spread > 1e-4 * max(1.0, float(ratios.median())):
                failed.append(sym)
                print(f'{i}/{len(short)} {sym} FAIL (ragged seam: ratios '
                      f'{ratios.min():.6f}..{ratios.max():.6f})', flush=True)
                continue
            ratio = float(ratios.iloc[-1])
            note = f'seam ratio {ratio:.6f} over {len(overlap)} days'
        new = fetched[pd.to_datetime(fetched.date) > pd.to_datetime(stored.date).max()].copy()
        if len(new):
            for col in ('open', 'high', 'low', 'close'):
                new[col] = new[col] * ratio
            new['amount'] = new.close * new.volume
            out = pd.concat([stored, new], ignore_index=True).sort_values('date')
            out.to_parquet(path, index=False)
        last = pd.to_datetime(pd.read_parquet(path, columns=['date']).date).max()
        print(f'{i}/{len(short)} {sym} +{len(new)} rows -> {last.date()} ({note})', flush=True)
        time.sleep(1.5)
    print(f'\nfailed: {failed or "none"}')


if __name__ == '__main__':
    main()
