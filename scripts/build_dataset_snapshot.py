"""Freeze the 580-name bridge on explicit sessions and observed bars."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.data import FEATURES, aggregate_weekly
from quant_mvp.hierarchy_data import align_observed_features, market_features
from prepare_hierarchy_580_mon import PATH_SETS

TZ = 'Asia/Shanghai'
BAR = ['open', 'high', 'low', 'close']


def sha256(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def usable_bars(frame):
    prices = frame[BAR].to_numpy(dtype=float)
    volume = frame.volume.to_numpy(dtype=float)
    amount = frame.amount.to_numpy(dtype=float)
    return (np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
            & frame.low.le(frame[['open', 'close']].min(axis=1))
            & frame.high.ge(frame[['open', 'close']].max(axis=1))
            & np.isfinite(volume) & (volume > 0) & np.isfinite(amount) & (amount >= 0))


def bridge_path_features(daily):
    """Six path features using vectorized reductions over traded bars."""
    close = np.log(daily.close)
    opening = np.log(daily.open)
    frame = pd.DataFrame(dict(
        week=daily.date.dt.to_period('W-FRI').dt.end_time.dt.normalize(),
        ret=close.diff(), overnight=opening-close.shift(1), intraday=close-opening,
        amount=daily.amount,
    )).dropna(subset=['ret'])
    groups = frame.groupby('week', sort=True)
    pos = groups.cumcount()
    size = groups.ret.transform('size')
    half = size // 2
    frame['front'] = frame.ret.where(pos < half, 0) - frame.ret.where(pos >= size-half, 0)
    frame['back'] = frame.amount.where(pos >= size-2, 0)
    result = frame.groupby('week', sort=True).agg(
        d_on=('overnight', 'sum'), d_in=('intraday', 'sum'), dfront=('front', 'sum'),
        d_onn=('overnight', 'min'), d_back=('back', 'sum'), d_mon=('ret', 'first'),
        total=('amount', 'sum'),
    )
    result['d_back'] /= result.total.where(result.total > 0)
    return result.drop(columns='total')


def sessions_by_week(sessions, anchors):
    sessions = pd.DatetimeIndex(sessions)
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError('calendar must be ordered, non-null and unique')
    groups = pd.Series(sessions, index=sessions.to_period('W-FRI').end_time.normalize())
    active = groups.groupby(level=0).agg(['min', 'max'])
    active['entry_date'] = active['min'].shift(-1)
    active['exit_date'] = active['min'].shift(-2)
    weeks = active.reindex(anchors)
    weeks['decision_at'] = pd.Series(
        (anchors + pd.Timedelta(hours=18)).tz_localize(TZ), index=anchors
    ).where(weeks['max'].notna())
    for label, shift in [('entry_at', 'entry_date'), ('exit_at', 'exit_date')]:
        weeks[label] = (weeks[shift] + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(TZ)
    weeks.index.name = 'date'
    return weeks.rename(columns={'min': 'first_session', 'max': 'last_session'})


def week_labels(weeks, bars, symbol, cutoff):
    opening = bars.set_index('date').open
    entry = weeks.entry_date.map(opening)
    exit_ = weeks.exit_date.map(opening)
    # Historical vendor feeds have no archived auction dissemination times.
    # Use the exit day's conservative evening availability assumption.
    known = (weeks.exit_date + pd.Timedelta(hours=18)).dt.tz_localize(TZ)
    valid = (weeks.decision_at.notna() & entry.gt(0) & exit_.gt(0)
             & known.lt(cutoff))
    ret = np.log((exit_ / entry).where(valid))
    reason = np.select(
        [weeks.decision_at.isna(), known.isna() | known.ge(cutoff),
         entry.isna(), exit_.isna()],
        ['market_closed', 'not_mature', 'no_entry_open', 'no_exit_open'], default='')
    return weeks[['decision_at', 'entry_at', 'exit_at']].assign(
        symbol=symbol, label_available_at=known.where(valid), ret=ret,
        valid=valid, censor_reason=reason,
    ).reset_index()


def read_bars(path, end, symbols):
    frame = pd.read_parquet(path, columns=['date', 'symbol', *BAR, 'volume', 'amount'],
                            filters=[('date', '<', end.to_datetime64())])
    frame = frame[frame.symbol.isin(symbols)].copy()
    frame.date = pd.to_datetime(frame.date)
    if frame.date.isna().any() or frame.duplicated(['date', 'symbol']).any():
        raise ValueError(f'invalid daily keys: {path}')
    return frame


def build(raw_path, hfq_path, universe_path, calendar_path, end, out, *,
          start='2000-01-07', industry_path=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    cutoff = pd.Timestamp(end, tz=TZ)
    end = cutoff.tz_localize(None)
    inputs = [Path(p).resolve() for p in (raw_path, hfq_path, universe_path, calendar_path)]
    if industry_path is not None:
        inputs.extend([industry_path.resolve(), (industry_path.parent/'manifest.json').resolve()])
    sources = {str(path): sha256(path) for path in inputs}
    universe = pd.read_csv(universe_path)
    if universe.symbol.isna().any() or not universe.symbol.is_unique:
        raise ValueError('universe must have unique symbols')
    symbols = set(universe.symbol)
    raw = read_bars(raw_path, end, symbols)
    hfq = read_bars(hfq_path, end, symbols)
    calendar = pd.read_parquet(calendar_path, columns=['trade_date'])
    dates = pd.DatetimeIndex(pd.to_datetime(calendar.trade_date))
    anchors = pd.date_range(start, end - pd.Timedelta(days=1), freq='W-FRI')
    if not len(anchors) or dates.min() > anchors[0] or dates.max() < end - pd.Timedelta(days=7):
        raise ValueError('calendar does not cover requested snapshot')
    weeks = sessions_by_week(dates[dates < end], anchors)
    outside = ~raw.date.isin(dates)
    raw_ok = usable_bars(raw) & ~outside
    hfq_ok = usable_bars(hfq)
    raw_clean = raw.loc[raw_ok, ['date', 'symbol', 'volume', 'amount']]
    paired = hfq.loc[hfq_ok, ['date', 'symbol', *BAR]].merge(
        raw_clean, on=['date', 'symbol'], how='inner', validate='one_to_one')
    missing = symbols.difference(paired.symbol.unique())
    if missing:
        raise ValueError(f'no valid daily bridge for {sorted(missing)}')
    del raw, hfq, raw_clean
    parts, labels = [], []
    for symbol, daily in paired.groupby('symbol', sort=True):
        daily = daily.sort_values('date')
        weekly = aggregate_weekly(daily)
        aligned = weekly.set_index('date').reindex(anchors)
        aligned[FEATURES] = align_observed_features(weekly, anchors)
        aligned[PATH_SETS['path6']] = bridge_path_features(daily).reindex(anchors).ffill()
        aligned['symbol'] = symbol
        aligned['observed'] = aligned.close.notna()
        parts.append(aligned.rename_axis('date').reset_index())
        labels.append(week_labels(weeks, daily, symbol, cutoff))
    panel = pd.concat(parts, ignore_index=True)
    targets = pd.concat(labels, ignore_index=True)
    if not targets.loc[targets.valid, 'label_available_at'].lt(cutoff).all():
        raise AssertionError('unmatured label passed')
    if panel.loc[panel.observed, 'date'].isin(weeks.index[weeks.decision_at.isna()]).any():
        raise AssertionError('observed bar during a closed week')
    staging = out.with_name(out.name + '.partial')
    staging.mkdir(parents=True)
    panel.to_parquet(staging / 'weekly.parquet', index=False)
    targets.to_parquet(staging / 'labels.parquet', index=False)
    weeks.reset_index().to_parquet(staging / 'sessions.parquet', index=False)
    market_features(panel).rename_axis('date').reset_index().to_csv(
        staging / 'market_features.csv', index=False)
    shutil.copyfile(universe_path, staging / 'universe.csv')
    industry_metadata = {}
    if industry_path is not None:
        industry_manifest = json.loads((industry_path.parent/'manifest.json').read_text(encoding='utf-8'))
        dated = pd.read_parquet(industry_path, columns=['date','symbol','industry_id',
                                                       'available_at','decision_at'])
        dated = dated[dated.date.isin(anchors) & dated.symbol.isin(symbols)]
        if dated.duplicated(['date','symbol']).any():
            raise ValueError('dated industry metadata is not unique')
        timed = dated.merge(weeks[['decision_at']].reset_index(), on='date',
                            suffixes=('', '_expected'), validate='many_to_one')
        if not timed.decision_at.eq(timed.decision_at_expected).all():
            raise ValueError('industry decision timestamps differ from the snapshot calendar')
        dated.to_parquet(staging/'industry_ids.parquet', index=False)
        industry_metadata = {
            'industry_vocabulary': industry_manifest['industry_vocabulary'],
            'unknown_industry_id': industry_manifest['unknown_industry_id'],
        }
    if any(sha256(path) != sources[str(path)] for path in inputs):
        raise ValueError('snapshot inputs changed while the build was running')
    manifest = {
        'schema_version': 2, 'quality_level': 'Q1', 'evidence_mode': 'latest_history',
        'timezone': TZ, 'end_exclusive': cutoff.isoformat(),
        'sources': sources, 'builder_sha256': sha256(__file__),
        'files': {p.name: sha256(p) for p in sorted(staging.iterdir())},
        'features': FEATURES + PATH_SETS['path6'],
        'n_weeks': len(anchors), 'n_stocks': len(symbols),
        'market_closed_weeks': int(weeks.decision_at.isna().sum()),
        'valid_label_rows': int(targets.valid.sum()),
        'censor_counts': targets.censor_reason.value_counts().to_dict(),
        'raw_bar_rejected': int((~raw_ok).sum()),
        'raw_days_outside_calendar': int(outside.sum()),
        'hfq_bar_rejected': int((~hfq_ok).sum()),
        'raw_accepted_without_hfq': int(raw_ok.sum() - len(paired)),
        'hfq_accepted_without_raw': int(hfq_ok.sum() - len(paired)),
        'limitations': ['fixed survivor pool',
                        'historical industry diagnostic with incomplete timestamp coverage'
                        if industry_path else 'static industry',
                        'vendor historical adjustments without vintages',
                        'assumed evening availability, vendor session calendar',
                        'returns are adjusted opening-price targets, not fills'],
        **industry_metadata,
    }
    manifest['snapshot_id'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    (staging / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    staging.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT/'data/akshare_580_daily/daily_raw/daily.parquet')
    parser.add_argument('--hfq', type=Path, default=ROOT/'data/akshare_580_daily/daily_hfq/daily.parquet')
    parser.add_argument('--universe', type=Path, default=ROOT/'data/sw_580_observed_features_2000_fri_path30/universe.csv')
    parser.add_argument('--calendar', required=True, type=Path)
    parser.add_argument('--industry', type=Path)
    parser.add_argument('--end', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    manifest = build(args.raw, args.hfq, args.universe, args.calendar, args.end, args.out,
                     industry_path=args.industry)
    print(json.dumps({k: manifest[k] for k in ('snapshot_id', 'n_weeks', 'n_stocks',
                                               'valid_label_rows', 'censor_counts')}), flush=True)


if __name__ == '__main__':
    main()
