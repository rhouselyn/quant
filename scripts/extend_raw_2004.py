"""Backfill the 580-stock universe's daily bars before 2014 (target 2004).

The original screen (prepare_sw_file_weekly.py) hard-coded
``_yahoo_one(symbol, '2014-01-01', ...)`` so every raw file in
``data/sw_file_20/raw`` starts at 2014-01-02.  Yahoo still serves the full
history through the same public chart endpoint, and a refetched window
reproduces the existing files bar-for-bar (same adjclose/close factor), so
this script re-downloads each universe symbol from START to the same CUTOFF
into ``data/sw_file_20/raw_2004/`` — a separate folder, leaving every existing
cache untouched.

The script is resumable: symbols whose target file already exists are skipped,
so an interrupted run can simply be re-run.

Run:  python scripts/extend_raw_2004.py
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.data import _yahoo_one

UNIVERSE_SRC = Path('data/sw_580_observed_features/universe.csv')
OUT = Path('data/sw_file_20/raw_2004')
# Yahoo serves at least 2003-12 for main board; ChiNext/late listings simply
# return their listing date.  One shared window keeps the adj factor uniform.
# Overridable from the CLI (scripts/live_pipeline.py drives the weekly refresh).
START, END = '2003-12-01', '2026-10-31'
CUTOFF = pd.Timestamp('2026-10-30')
# Refetch whenever the stored file stops short of the last complete Friday,
# so a rerun after a new week of trading refreshes existing files too.
COMPLETE_THROUGH = pd.Timestamp('2026-10-30')


def fetch_one(symbol: str) -> dict:
    target = OUT / f'{symbol}.parquet'
    if target.exists():
        try:
            if pd.to_datetime(pd.read_parquet(target, columns=['date'])['date']).max() >= COMPLETE_THROUGH:
                return dict(symbol=symbol, status='cached')
        except Exception:
            pass
    for attempt in range(3):
        daily = _yahoo_one(symbol, START, END)
        if daily is not None and not daily.empty:
            daily = daily[pd.to_datetime(daily['date']) <= CUTOFF]
            daily.to_parquet(target, index=False)
            observed = daily[daily.volume > 0]
            return dict(symbol=symbol, status='ok', rows=len(daily),
                        first=str(daily.date.min().date()),
                        first_observed=str(observed.date.min().date()) if len(observed) else '')
        time.sleep(2 * (attempt + 1))
    return dict(symbol=symbol, status='failed')


def main() -> None:
    global END, CUTOFF, COMPLETE_THROUGH
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--end', default=END, help='yahoo fetch end (exclusive-ish), e.g. 2026-11-01')
    ap.add_argument('--cutoff', default=str(CUTOFF.date()), help='drop bars after this date (anchor Friday)')
    ap.add_argument('--complete-through', default=str(COMPLETE_THROUGH.date()),
                    help='a stored file is reused only if its last bar reaches this date')
    ap.add_argument('--universe', default=str(UNIVERSE_SRC))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    END = a.end
    CUTOFF = pd.Timestamp(a.cutoff)
    COMPLETE_THROUGH = pd.Timestamp(a.complete_through)
    universe_src, out_dir = Path(a.universe), Path(a.out)

    symbols = pd.read_csv(universe_src)['symbol'].tolist()
    globals()['UNIVERSE_SRC'], globals()['OUT'] = universe_src, out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    audit, failed = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, row in enumerate(pool.map(fetch_one, symbols), 1):
            audit.append(row)
            if row['status'] == 'failed':
                failed.append(row['symbol'])
            if i % 50 == 0:
                print(f'{i}/{len(symbols)} done, {len(failed)} failed', flush=True)
    frame = pd.DataFrame(audit)
    frame.to_csv(OUT / 'backfill_audit.csv', index=False)
    ok = frame[frame.status.isin(['ok', 'cached'])]
    starts = pd.to_datetime(ok.first_observed.replace('', pd.NA))
    print(f'{len(ok)}/{len(symbols)} downloaded; failed: {failed or "none"}')
    print('first observed week quantiles (by year):')
    print(starts.dt.year.value_counts().sort_index().to_string())
    # Seam check: refetched 2014+ must reproduce the original screen up to
    # (a) yahoo JSON float noise (~1e-6 in log space) and (b) a per-symbol
    # constant adj-factor shift when a new ex-dividend event happened between
    # the two download dates.  Both leave daily log-returns identical; a real
    # revision (added/removed/corrected bars) does not.
    mismatched = []
    for row in ok.itertuples():
        old_path = next((Path(f) / f'{row.symbol}.parquet' for f in
                         ['data/sw_file_20/raw', 'data/csi800/raw', 'data/yahoo_500_raw']
                         if (Path(f) / f'{row.symbol}.parquet').exists()), None)
        if old_path is None:
            continue
        old = pd.read_parquet(old_path)
        new = pd.read_parquet(OUT / f'{row.symbol}.parquet')
        m = old.merge(new, on='date', suffixes=('_o', '_n'))
        m = m[m.date >= '2014-01-02'].sort_values('date')
        if len(m) != len(old):
            mismatched.append(row.symbol)
            continue
        ret_diff = (np.log(m.close_n).diff() - np.log(m.close_o).diff()).abs().max()
        if ret_diff > 1e-4:
            mismatched.append(row.symbol)
    print(f'seam check vs data/sw_file_20/raw: {len(mismatched)} mismatched of {len(ok)}')
    if mismatched:
        print('mismatched symbols:', mismatched[:20])
    (OUT / 'backfill_manifest.json').write_text(json.dumps(
        dict(start=START, end=END, cutoff=str(CUTOFF.date()), n_symbols=len(symbols),
             n_ok=int((frame.status.isin(['ok', 'cached'])).sum()),
             failed=failed, seam_mismatched=mismatched), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
