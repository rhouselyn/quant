"""Coverage by listing status, venue, board and calendar year for one release."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from r1111_common import sha256


def coverage(archive, release):
    manifest = archive/'manifests'/f'{release}.json'
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    if 'security_master' not in meta['datasets'] or 'daily' not in meta['datasets']:
        raise ValueError('coverage requires a release with daily bars and a roster')
    if 'coverage' not in meta:
        raise ValueError('this release has no roster cutoff')
    cutoff = pd.Timestamp(meta['coverage']['cutoff'])
    directory = archive/'silver'/release
    master = pd.read_parquet(directory/'security_master/part.parquet')
    if master.security_id.isna().any() or not master.security_id.is_unique:
        raise ValueError('roster IDs must be unique')
    calendar = archive/'calendar/sina_trade_dates.parquet'
    sessions = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(calendar).trade_date))
    bars = ds.dataset(directory/'daily', format='parquet', partitioning='hive')
    frames = []
    unknown_lifetime = master.list_at.isna() | (
        master.status.eq('delisted') & master.delist_at.isna())
    low = master.list_at.fillna(sessions[0]).to_numpy()
    high = master.delist_at.fillna(cutoff).clip(upper=cutoff).to_numpy()
    for year in range(sessions[0].year, cutoff.year+1):
        days = sessions[(sessions.year == year) & (sessions <= cutoff)]
        a = bars.to_table(filter=ds.field('year') == year,
                          columns=['trade_date','security_id','traded']).to_pandas()
        if a.duplicated(['security_id','trade_date']).any():
            raise ValueError(f'duplicate daily key in {year}')
        a.trade_date = pd.to_datetime(a.trade_date)
        a = a.merge(master[['security_id','list_at','delist_at']], on='security_id',
                    validate='many_to_one', how='left', indicator=True)
        if not a['_merge'].eq('both').all():
            raise ValueError('daily data includes an unregistered identity')
        a['matched_trade'] = (a.traded & a.trade_date.isin(days)
                              & (a.list_at.isna() | a.trade_date.ge(a.list_at))
                              & (a.delist_at.isna() | a.trade_date.le(a.delist_at)))
        counts = a.groupby('security_id').matched_trade.agg(['size','sum'])
        expected = np.maximum(days.searchsorted(high, side='right')-days.searchsorted(low),0)
        detail = master[['security_id','venue','board','status']].join(
            counts, on='security_id').fillna({'size':0,'sum':0})
        detail['year'] = year
        detail['requested_session_slots'] = expected
        detail['unmatched_slots'] = expected - detail['sum']
        detail['unknown_lifetime'] = unknown_lifetime
        detail = detail.loc[detail.requested_session_slots.gt(0) | detail['size'].gt(0)]
        frames.append(detail)
    rows = pd.concat(frames, ignore_index=True).rename(
        columns={'size':'bars', 'sum':'traded_sessions'})
    keys = ['year','venue','board','status']
    totals = rows.groupby(keys, dropna=False).agg(
        securities=('security_id','size'), bars=('bars','sum'),
        traded_sessions=('traded_sessions','sum'),
        requested_session_slots=('requested_session_slots','sum'),
        unmatched_slots=('unmatched_slots','sum'),
        unknown_lifetime=('unknown_lifetime','sum'),
    ).reset_index()
    return rows, totals, manifest, calendar


def publish_coverage(archive, release, out):
    if out.exists():
        raise FileExistsError(out)
    detail, aggregate, manifest, calendar = coverage(archive, release)
    staging = out.with_name(out.name+'.partial')
    staging.mkdir(parents=True)
    detail.to_parquet(staging/'security_year.parquet', index=False)
    aggregate.to_csv(staging/'coverage.csv', index=False)
    (staging/'manifest.json').write_text(json.dumps({
        'release': release, 'release_sha256': sha256(manifest),
        'calendar_sha256': sha256(calendar),
        'interpretation': 'nominal slots from listing dates and a vendor exchange calendar; unmatched slots include halts, supplier omissions and pending requests',
        'aggregate_rows': len(aggregate), 'detail_rows': len(detail),
    }, indent=2), encoding='utf-8')
    staging.rename(out)
    print(f'{len(detail)} security-years audited for {release}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=Path('data/ashare_v2'))
    p.add_argument('--release', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    publish_coverage(args.archive, args.release, args.out)


if __name__ == '__main__':
    main()
