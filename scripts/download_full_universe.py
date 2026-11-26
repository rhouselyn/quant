"""Backfill + refresh daily bars for an arbitrary A-share universe.

Generalises ``extend_raw_2004.py`` (which is hard-wired to the 580-stock
canonical list) so the full local pool can be brought to one common window:
2003-12-01 (Yahoo's earliest reliable main-board date) through the latest
trading day.  Nothing in the existing folders is modified: every file is
written into ``--out``.

Resumable: a symbol whose target file already reaches ``--complete-through``
is skipped, so an interrupted run can simply be re-run.

Usage:
  python scripts/download_full_universe.py                       # full pool
  python scripts/download_full_universe.py --threads 8 --start 2003-12-01
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.data import _yahoo_one


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--symbols', default='data/universe_full_1893.csv',
                    help='CSV with a symbol column')
    ap.add_argument('--out', default='data/sw_full_1893/raw_2004')
    ap.add_argument('--start', default='2003-12-01')
    ap.add_argument('--end', default='2026-10-29',
                    help='exclusive fetch bound; keep it past the last trading day')
    ap.add_argument('--complete-through', default='2026-10-27',
                    help='a cached file reaching this date is considered current')
    ap.add_argument('--threads', type=int, default=8)
    return ap.parse_args()


def fetch_one(symbol, out, start, end, complete_through):
    target = out / f'{symbol}.parquet'
    if target.exists():
        try:
            last = pd.to_datetime(pd.read_parquet(target, columns=['date'])['date']).max()
            if last >= complete_through:
                return dict(symbol=symbol, status='cached', rows=None, first=None, last=str(last.date()))
        except Exception:
            pass
    for attempt in range(3):
        daily = _yahoo_one(symbol, start, end)
        if daily is not None and not daily.empty:
            daily = daily[pd.to_datetime(daily['date']) <= pd.Timestamp(complete_through)]
            if daily.empty:
                return dict(symbol=symbol, status='empty_window')
            daily.to_parquet(target, index=False)
            return dict(symbol=symbol, status='ok', rows=len(daily),
                        first=str(pd.to_datetime(daily.date).min().date()),
                        last=str(pd.to_datetime(daily.date).max().date()))
        time.sleep(2 * (attempt + 1))
    return dict(symbol=symbol, status='failed', rows=None, first=None, last=None)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    symbols = pd.read_csv(args.symbols)['symbol'].tolist()
    complete_through = pd.Timestamp(args.complete_through)
    print(f'{len(symbols)} symbols -> {out} | {args.start} .. {args.complete_through} | '
          f'{args.threads} threads', flush=True)

    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = [pool.submit(fetch_one, s, out, args.start, args.end, complete_through)
                   for s in symbols]
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(symbols):
                ok = sum(r['status'] == 'ok' for r in rows)
                cached = sum(r['status'] == 'cached' for r in rows)
                print(f'{done}/{len(symbols)} done | fetched {ok} | cached {cached} | '
                      f'failed {sum(r["status"] == "failed" for r in rows)}', flush=True)

    log = pd.DataFrame(rows).sort_values('symbol')
    log.to_csv(Path(args.out).parent / 'download_audit.csv', index=False)
    failed = log[log.status == 'failed']
    print(f'\nfinished: {len(log)} symbols | ok {(log.status == "ok").sum()} | '
          f'cached {(log.status == "cached").sum()} | failed {len(failed)}')
    if len(failed):
        print('failed symbols:', failed.symbol.tolist()[:20])


if __name__ == '__main__':
    main()
