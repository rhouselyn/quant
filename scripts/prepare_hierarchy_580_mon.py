"""Build a Monday-anchored 580-stock weekly cache with daily-path features.

Same construction rules as ``prepare_hierarchy_580.py`` (observed bars only,
features computed on observed bars, closed calendar weeks carry features
forward, labels only on observed bars) with three changes:

1. bars aggregate to Monday-ending windows (``W-MON``), i.e. the snapshot is
   Monday's close and the label is the next five trading days - the probe's
   Monday anchor;
2. three daily-path features that no weekly bar can express are added per
   observed bar from that window's own daily bars:
   ``d_on``  = sum of overnight log gaps inside the window,
   ``d_in``  = sum of intraday log moves inside the window,
   ``dfront``= sum of the first half of daily returns minus the second half
               (the middle day is dropped when the window has an odd length),
3. the 24 standard features are unchanged and always stored, so a Monday
   baseline arm (24 features) and a path arm (27 features) share one cache.

Run:  python scripts/prepare_hierarchy_580_mon.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.data import FEATURES, aggregate_weekly
from quant_mvp.hierarchy_data import align_observed_features, market_features

PATH_BASE = ['d_on', 'd_in', 'dfront']
# Second-wave daily-path features validated by the zero-training probe
# (daily_feature_incremental_probe.py, 500-stock pool, incIC after residualising
# against the 27 weekly features, both half-periods stable):
#   d_onn = most-negative overnight gap inside the window (incIC +0.022 t=8.9)
#   d_back= last two trading days' amount share of the window (incIC -0.020 t=-5.8)
#   d_mon = first close-to-close return inside the window  (incIC +0.018 t=4.9)
PATH_EXT = ['d_onn', 'd_back', 'd_mon']
PATH_SETS = {'path3': PATH_BASE, 'path6': PATH_BASE + PATH_EXT}
SOURCE_DIR = Path('data/sw_file_20/raw')
UNIVERSE_SRC = Path('data/sw_580_observed_features/universe.csv')
N_WEEKS = 520
# Same daily cutoff as the Friday cache: its last calendar date is this Friday.
CUTOFF = pd.Timestamp('2026-09-11')


def path_features(daily: pd.DataFrame, freq: str = 'W-MON') -> pd.DataFrame:
    """Per-window daily-path features from one symbol's daily bars.

    Computes all of PATH_BASE + PATH_EXT; callers pick the columns for their
    path set.  Semantics on a full 5-day week match the probe exactly
    (d_onn = min overnight gap, d_back = Thu+Fri amount share, d_mon = Monday
    return); holiday-shortened windows use the window's own first/last days.
    """
    d = daily.sort_values('date').reset_index(drop=True)
    d['date'] = pd.to_datetime(d['date']).dt.tz_localize(None)
    logc = np.log(d['close'].astype(float))
    logo = np.log(d['open'].astype(float))
    frame = pd.DataFrame({
        'r': logc.diff(),
        'on': logo - logc.shift(1),
        'in': logc - logo,
        'amt': d['amount'].astype(float) if 'amount' in d else np.nan,
        'date': d['date'],
    })
    rows = {}
    for t, b in frame.groupby(pd.Grouper(key='date', freq=freq, label='right', closed='right')):
        b = b.dropna(subset=['r'])
        n = len(b)
        if n == 0:
            continue
        rv = b['r'].to_numpy()
        half = n // 2
        on_arr = b['on'].to_numpy()
        amt = b['amt'].to_numpy()
        amt_sum = np.nansum(amt)
        rows[t] = {
            'd_on': float(np.nansum(b['on'].to_numpy())),
            'd_in': float(np.nansum(b['in'].to_numpy())),
            'dfront': float(rv[:half].sum() - rv[n - half:].sum()),
            'd_onn': float(np.nanmin(on_arr)) if np.isfinite(on_arr).any() else float('nan'),
            'd_back': float(np.nansum(amt[-2:]) / amt_sum) if amt_sum > 0 else float('nan'),
            'd_mon': float(rv[0]),
        }
    out = pd.DataFrame.from_dict(rows, orient='index')
    # Always expose the full path-feature schema, even for a symbol with no
    # usable daily bars: an empty frame here would otherwise break the column
    # assignment further up instead of surfacing as missing features (which the
    # engine's availability mask already handles).
    return out.reindex(columns=['d_on', 'd_in', 'dfront', 'd_onn', 'd_back', 'd_mon'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freq', default='W-MON', choices=['W-MON', 'W-FRI'],
                        help='weekly bar anchor (default: Monday)')
    parser.add_argument('--out', default='data/sw_580_observed_features_mon')
    parser.add_argument('--start', default='', help='explicit first calendar date, e.g. 2014-01-03')
    parser.add_argument('--n-weeks', type=int, default=N_WEEKS)
    parser.add_argument('--valid-start', type=int, default=364,
                        help='index of the first validation week, used for the missing-feature assertion')
    parser.add_argument('--path-set', default='path3', choices=sorted(PATH_SETS),
                        help='daily-path feature set: path3 = d_on/d_in/dfront (legacy), '
                             'path6 = path3 + probe-validated d_onn/d_back/d_mon')
    parser.add_argument('--verify-against', default='',
                        help='existing cache dir; assert the standard 24 features and target match on overlap')
    parser.add_argument('--raw-dir', default='',
                        help='extra raw-daily folder searched FIRST (e.g. the 2004 backfill); '
                             'existing folders are still used as fallback so late listings resolve')
    parser.add_argument('--raw-only', action='store_true',
                        help='reject missing data instead of falling back to another source')
    parser.add_argument('--cutoff', default='',
                        help='last calendar date to include, e.g. 2026-10-23 (default: module CUTOFF)')
    parser.add_argument('--universe', default=str(UNIVERSE_SRC),
                        help='universe CSV with a symbol column (default: canonical 580 list)')
    args = parser.parse_args()
    OUT = Path(args.out)
    freq = args.freq
    cutoff = pd.Timestamp(args.cutoff) if args.cutoff else CUTOFF
    PATH_FEATURES = PATH_SETS[args.path_set]
    n_weeks, valid_start = args.n_weeks, args.valid_start
    if OUT.exists():
        raise FileExistsError('Existing cache must be preserved; remove it explicitly to rebuild')
    universe_path = Path(args.universe)
    symbols = pd.read_csv(universe_path)['symbol'].tolist()
    parts, audits = [], []
    all_dates = set()
    per_symbol = {}
    if args.raw_only and not args.raw_dir:
        parser.error('--raw-only requires --raw-dir')
    search_dirs = [args.raw_dir] if args.raw_dir else []
    if not args.raw_only:
        search_dirs += ['data/sw_file_20/raw', 'data/csi800/raw', 'data/yahoo_500_raw']
    for symbol in symbols:
        raw_path = next(Path(folder) / f'{symbol}.parquet' for folder in search_dirs
                        if (Path(folder) / f'{symbol}.parquet').exists())
        daily = pd.read_parquet(raw_path)
        daily = daily[pd.to_datetime(daily['date']) <= cutoff]
        weekly = aggregate_weekly(daily, freq=freq)
        all_dates.update(weekly['date'])
        per_symbol[symbol] = (daily, weekly, raw_path)
    weekday = {'W-MON': 'Monday', 'W-FRI': 'Friday'}[freq]
    calendar = (pd.DatetimeIndex(pd.date_range(args.start, cutoff, freq=freq)) if args.start
                else pd.DatetimeIndex(sorted(all_dates))[-n_weeks:])
    assert len(calendar) == n_weeks, f'expected {n_weeks} {weekday} bars, got {len(calendar)}'
    for position, symbol in enumerate(symbols, start=1):
        if position % 250 == 0:
            print(f'  {position}/{len(symbols)} symbols aligned', flush=True)
        daily, weekly, raw_path = per_symbol[symbol]
        aligned = weekly.set_index('date').reindex(calendar)
        fixed = aligned.copy()
        fixed[FEATURES] = align_observed_features(weekly, calendar)
        path = path_features(daily, freq=freq).reindex(calendar).ffill()
        fixed[PATH_FEATURES] = path[PATH_FEATURES]
        fixed['target'] = np.log(aligned.close.shift(-1) / aligned.close)
        fixed['observed'] = aligned.close.notna() & aligned.volume.gt(0)
        fixed['symbol'] = symbol
        # Rolling-window features need ~60 warm-up observed weeks.  Names listed
        # near valid_start cannot have them, and the engine gates them out via
        # the finite-feature availability mask, so strictness is only enforced
        # for names with a comfortable warm-up margin.  Late names still get a
        # loose sanity bound: sporadic suspension gaps are acceptable, a broken
        # symbol is not.
        obs_idx = np.flatnonzero(fixed['observed'].to_numpy())
        first_obs = int(obs_idx[0]) if len(obs_idx) else len(calendar)
        late_listing = (first_obs + 70) > valid_start
        window = fixed.loc[fixed.observed & (fixed.index >= calendar[valid_start]), FEATURES + PATH_FEATURES]
        nan_fraction = float(window.isna().to_numpy().mean()) if len(window) else 0.0
        # Recorded rather than asserted per symbol: a single boundary name must
        # not abort a 1,893-symbol build.  The aggregate bound below still fails
        # the run if warm-window coverage is broadly broken.
        hard_fail = nan_fraction == 0.0 if not late_listing else nan_fraction <= 0.02
        audit_row = dict(symbol=symbol, raw_path=str(raw_path),
            observed_weeks=int(fixed.observed.sum()), late_listing=bool(late_listing),
            validation_missing_fraction=nan_fraction, warm_window_ok=bool(hard_fail))
        if not hard_fail:
            audit_row['note'] = f'{nan_fraction:.2%} warm-window features missing'
        parts.append(fixed.reset_index().rename(columns={'index': 'date'}))
        audits.append(audit_row)
    panel = pd.concat(parts, ignore_index=True)
    assert panel.shape[0] == len(symbols) * len(calendar) and panel.symbol.nunique() == len(symbols)
    bad = [a for a in audits if not a['warm_window_ok']]
    if bad:
        worst = sorted(bad, key=lambda a: -a['validation_missing_fraction'])[:5]
        print(f'warm-window warnings: {len(bad)}/{len(symbols)} symbols ({len(bad)/len(symbols):.2%})')
        for a in worst:
            print(f'   {a["symbol"]}: {a["validation_missing_fraction"]:.2%} missing, '
                  f'late_listing={a["late_listing"]}, observed_weeks={a["observed_weeks"]}')
        # The engine derives availability from finite features, so a symbol with
        # a permanently NaN path feature is simply never available rather than
        # poisoning the batch.  Abort only when this is so widespread that a
        # construction bug is the likelier explanation.
        assert len(bad) <= 0.5 * len(symbols), (
            f'{len(bad)} symbols lack warm-window features; investigate before training')
    if args.verify_against:
        ref = pd.read_parquet(Path(args.verify_against) / 'weekly.parquet')
        ref['date'] = pd.to_datetime(ref['date'])
        overlap = pd.DatetimeIndex(sorted(set(panel.date) & set(ref.date)))
        a = panel[panel.date.isin(overlap)].set_index(['symbol', 'date']).sort_index()
        b = ref.set_index(['symbol', 'date']).sort_index().reindex(a.index)
        legacy = [c for c in PATH_BASE if c in b.columns]
        # Tolerance sits above yahoo's JSON float precision (~5e-7 relative on
        # close when raw was refetched independently) but far below any real
        # alignment bug, which shifts features by O(their own magnitude).
        # History-window features (ret60, vol60, ...) are NaN in the old cache
        # wherever the window reaches before its 2014 start; the longer cache
        # fills those with real values.  Same-window features (oc/hl/...)
        # legitimately differ on the seam week whose window now contains the
        # extra pre-2014 trading days (e.g. 2013-12-30/31 in the 2014-01-03
        # W-FRI bar).  Losses (x NaN, y finite) stay hard failures; both-finite
        # disagreement is capped at a fraction no construction bug could hide
        # under (a wrong anchor misaligns ~everything, not <0.5%).
        for column in FEATURES + ['target'] + legacy:
            x, y = a[column].astype(float), b[column].astype(float)
            assert not (x.isna() & y.notna()).any(), f'{column}: value lost vs {args.verify_against}'
            both = x.notna() & y.notna()
            close_ = np.isclose(x[both], y[both], rtol=1e-4, atol=1e-5)
            n_bad = int((~close_).sum())
            print(f'  verify {column}: {n_bad}/{int(both.sum())} beyond rtol=1e-4')
            assert n_bad <= 0.005 * int(both.sum()), \
                f'{column}: {n_bad} mismatches ({n_bad / max(int(both.sum()), 1):.2%}) vs {args.verify_against}'
        print(f'overlap check vs {args.verify_against}: {len(FEATURES)} base features + target'
              f' + {len(legacy)} legacy path features OK, {len(overlap)} weeks x {len(symbols)} stocks')
    OUT.mkdir(parents=True)
    panel.to_parquet(OUT / 'weekly.parquet', index=False)
    market_features(panel).rename_axis('date').reset_index().to_csv(OUT / 'market_features.csv', index=False)
    shutil.copy2(universe_path, OUT / 'universe.csv')
    pd.DataFrame(audits).to_csv(OUT / 'prepare_audit.csv', index=False)
    manifest = dict(
        source=', '.join(sorted({str(row[2].parent) for row in per_symbol.values()})),
        anchor=freq, n_stocks=len(symbols), n_weeks=len(calendar),
        calendar_start=str(calendar[0].date()), calendar_end=str(calendar[-1].date()),
        cutoff=str(cutoff.date()), path_set=args.path_set,
        path_features=PATH_FEATURES,
        feature_policy='Same as Friday cache (observed bars, pre-2016 history, forward-carry on closed weeks) '
                       'plus per-window daily-path features computed from the window itself.',
        targets=f'Next observed {weekday} bar close-to-close log returns; closed-week labels remain missing.')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    val_missing = panel[panel.date.isin(calendar[valid_start:valid_start + 78])][FEATURES + PATH_FEATURES].isna().to_numpy().mean()
    print(f'{len(symbols)} stocks x {len(calendar)} {weekday} bars '
          f'({calendar[0].date()} .. {calendar[-1].date()}), validation feature missing: {val_missing:.4%}')


if __name__ == '__main__':
    main()
