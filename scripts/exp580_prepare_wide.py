"""Build the same-source wide raw pool used by experiment 580 / U1.

The canonical 580 cache is akshare *sina hfq* prices with raw volume/amount, kept
in ``data/sw_file_20/raw_ak2000``.  The existing 1,893 cache is a different
source (``data/sw_full_1893/raw_2004``, different adjustment basis and a
different last date), so it can only serve as the ``legacy_source_probe``.
This script extends the *same* source to the whole 1,893-name universe:

1. write the wide universe CSV (canonical 580 industry-id ordering, extended
   with the extra names mapped by SW L1 name);
2. copy the 580 canonical raw files into the wide raw folder, so every symbol
   resolves inside ONE folder and ``prepare_hierarchy_580_mon.py`` never falls
   back to another source;
3. download the remaining symbols with the same akshare call the canonical
   pipeline used, recording source / adjustment / fetch date / row count /
   first-last date / sha256 per symbol.

Nothing outside ``data/exp580_wide_ak`` is written; existing inputs are read
only.  Re-running is idempotent: symbols already present with a passing
provenance row are skipped.

    python scripts/exp580_prepare_wide.py --out data/exp580_wide_ak
    python scripts/exp580_prepare_wide.py --out data/exp580_wide_ak --download
"""
import argparse
import hashlib
import json
import shutil
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
BASE_UNIVERSE = ROOT / 'data/sw_580_observed_features_2000_fri_path30/universe.csv'
BASE_RAW = ROOT / 'data/sw_file_20/raw_ak2000'
WIDE_UNIVERSE = ROOT / 'data/sw_1893_full_2004_fri_path30/universe.csv'
COLUMNS = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
START, END = '20000101', '20261030'

_thread_local = threading.local()


def _session():
    """Per-thread requests.Session with retries.

    The sina endpoints drop TLS connections under load (the failure mode is an
    SSLError mid-handshake), and akshare calls the module-level ``requests.get``,
    so the retrying session has to be installed on that function.
    """
    import requests
    import urllib3
    from requests.adapters import HTTPAdapter

    urllib3.disable_warnings()
    s = getattr(_thread_local, 'session', None)
    if s is None:
        s = requests.Session()
        s.mount('https://', HTTPAdapter(max_retries=urllib3.util.Retry(
            total=6, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])))
        _thread_local.session = s
    return s


def install_retrying_get():
    import requests

    if getattr(requests, '_exp580_patched', False):
        return
    original = requests.get

    def patched(url, **kwargs):
        kwargs.pop('stream', None)
        timeout = kwargs.pop('timeout', 40) or 40
        return _session().get(url, timeout=timeout, **kwargs)

    patched._exp580_original = original
    requests.get = patched
    requests._exp580_patched = True


def to_sina_symbol(code):
    num, exch = code.split('.')
    return ('sh' if exch in ('SS', 'SH') else 'sz') + num


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build_universe(out):
    """Canonical 580 rows verbatim, plus the extra names mapped by SW L1 name."""
    base = pd.read_csv(BASE_UNIVERSE)
    wide = pd.read_csv(WIDE_UNIVERSE)
    mapping = base.drop_duplicates('industry_l1').set_index('industry_l1')['industry_id']
    unknown = sorted(set(wide.industry_l1) - set(mapping.index))
    if unknown:
        raise ValueError(f'industry names missing from the canonical id map: {unknown}')
    extra = wide[~wide.symbol.isin(base.symbol)][['symbol', 'industry_l1', 'industry_l1_code']].copy()
    extra['industry_id'] = extra.industry_l1.map(mapping).astype(int)
    extra['is_baseline_member'] = False
    base = base.copy()
    base['is_baseline_member'] = True
    keep = ['symbol', 'industry_l1', 'industry_l1_code', 'industry_id', 'is_baseline_member']
    extra = extra[keep]
    base_out = base[keep].copy()
    universe = pd.concat([base_out, extra], ignore_index=True).sort_values('symbol').reset_index(drop=True)
    if universe.symbol.duplicated().any():
        raise ValueError('duplicate symbols in the wide universe')
    universe.to_csv(out / 'universe.csv', index=False)
    return universe


def load_provenance(path):
    if path.exists():
        return pd.read_csv(path).set_index('symbol').to_dict('index')
    return {}


def copy_baseline(raw_dir, universe, provenance):
    copied = 0
    for symbol in universe.loc[universe.is_baseline_member, 'symbol']:
        source = BASE_RAW / f'{symbol}.parquet'
        if not source.exists():
            raise FileNotFoundError(f'canonical raw file missing: {source}')
        target = raw_dir / f'{symbol}.parquet'
        if not target.exists():
            shutil.copy2(source, target)
            copied += 1
        frame = pd.read_parquet(target)
        provenance[symbol] = dict(
            symbol=symbol, origin='canonical_copy', source_dir=str(BASE_RAW.relative_to(ROOT)),
            adjust='hfq', fetched_at='', rows=len(frame),
            first=str(pd.to_datetime(frame.date).min().date()),
            last=str(pd.to_datetime(frame.date).max().date()),
            sha256=sha256(target), status='ok', note='copied from the canonical 580 raw folder')
    print(f'baseline raw copies: {copied} new, {len(universe.loc[universe.is_baseline_member])} total', flush=True)


def fetch_one(symbol):
    import akshare as ak

    target = None
    for attempt in range(4):
        try:
            frame = ak.stock_zh_a_daily(symbol=to_sina_symbol(symbol),
                                        start_date=START, end_date=END, adjust='hfq')
            if frame is None or frame.empty:
                return dict(symbol=symbol, status='empty', rows=0)
            frame = frame.reset_index() if 'date' not in frame.columns else frame
            frame = frame[[c for c in COLUMNS if c in frame.columns]].copy()
            frame['symbol'] = symbol
            frame['date'] = pd.to_datetime(frame['date'])
            frame = frame[COLUMNS].sort_values('date').reset_index(drop=True)
            return dict(symbol=symbol, status='ok', frame=frame, rows=len(frame))
        except Exception as error:                       # noqa: BLE001 - retry every failure
            target = f'{type(error).__name__}: {str(error)[:120]}'
            time.sleep(2 * (attempt + 1))
    return dict(symbol=symbol, status='fail', rows=0, note=target)


def download_missing(raw_dir, symbols, provenance, workers):
    todo = [s for s in symbols if provenance.get(s, {}).get('status') != 'ok']
    print(f'download target: {len(todo)} symbols', flush=True)
    if not todo:
        return provenance
    install_retrying_get()
    fetched = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, symbol): symbol for symbol in todo}
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            done += 1
            row = dict(symbol=symbol, origin='download', source='akshare stock_zh_a_daily (sina)',
                       adjust='hfq', fetched_at=fetched, rows=result['rows'],
                       first='', last='', sha256='', status=result['status'],
                       note=result.get('note', ''))
            if result['status'] == 'ok':
                path = raw_dir / f'{symbol}.parquet'
                result['frame'].to_parquet(path, index=False)
                row['first'] = str(result['frame'].date.min().date())
                row['last'] = str(result['frame'].date.max().date())
                row['sha256'] = sha256(path)
            provenance[symbol] = row
            if done % 50 == 0 or done == len(todo):
                bad = sum(1 for v in provenance.values() if v.get('status') != 'ok')
                print(f'  {done}/{len(todo)} fetched, {bad} not ok', flush=True)
    return provenance


def verify(raw_dir, universe):
    """No symbol may resolve outside ``raw_dir`` (no fallback source)."""
    missing = [s for s in universe.symbol if not (raw_dir / f'{s}.parquet').exists()]
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='data/exp580_wide_ak', help='output folder')
    parser.add_argument('--download', action='store_true',
                        help='fetch symbols that are not yet present (network)')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    raw_dir = out / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    universe = build_universe(out)
    universe.to_csv(out / 'universe_requested.csv', index=False)
    print(f'wide universe: {len(universe)} symbols '
          f'({int(universe.is_baseline_member.sum())} canonical + '
          f'{int((~universe.is_baseline_member).sum())} extra), '
          f'{universe.industry_id.nunique()} industries', flush=True)
    provenance = load_provenance(out / 'provenance.csv')
    copy_baseline(raw_dir, universe, provenance)
    if args.download:
        # A symbol already on disk from an earlier partial run still needs a row.
        for symbol in universe.symbol:
            path = raw_dir / f'{symbol}.parquet'
            if symbol not in provenance and path.exists():
                frame = pd.read_parquet(path)
                provenance[symbol] = dict(symbol=symbol, origin='local_existing', source='local file',
                                          adjust='hfq', fetched_at='', rows=len(frame),
                                          first=str(pd.to_datetime(frame.date).min().date()),
                                          last=str(pd.to_datetime(frame.date).max().date()),
                                          sha256=sha256(path), status='ok', note='pre-existing')
        provenance = download_missing(raw_dir, universe.symbol.tolist(), provenance, args.workers)
    rows = pd.DataFrame(list(provenance.values()))
    order = ['symbol', 'origin', 'source', 'adjust', 'fetched_at', 'rows', 'first', 'last',
             'sha256', 'status', 'note']
    rows = rows.reindex(columns=order).sort_values('symbol')
    rows.to_csv(out / 'provenance.csv', index=False)
    missing = verify(raw_dir, universe)
    # Names the source cannot serve are dropped from the usable universe with
    # an explicit record instead of being silently filled from another source.
    dropped = universe[universe.symbol.isin(missing)].copy()
    if len(dropped):
        dropped['reason'] = dropped.symbol.map(
            lambda s: provenance.get(s, {}).get('note', 'raw file missing'))
        dropped.to_csv(out / 'dropped_symbols.csv', index=False)
        universe = universe[~universe.symbol.isin(missing)].reset_index(drop=True)
        universe.to_csv(out / 'universe.csv', index=False)
    summary = dict(wide_symbols_requested=int(len(universe) + len(missing)),
                   wide_symbols_usable=int(len(universe)),
                   baseline_members=int(universe.is_baseline_member.sum()),
                   raw_files_present=int(len(universe)),
                   dropped=dropped[['symbol', 'industry_l1', 'reason']].to_dict('records')
                   if len(dropped) else [],
                   provenance_ok=int((rows.status == 'ok').sum()),
                   sources=rows.source.value_counts().to_dict())
    (out / 'prepare_manifest.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:1500], flush=True)
    if missing:
        print(f'WARNING: {len(missing)} symbols still missing a raw file', flush=True)


if __name__ == '__main__':
    main()
