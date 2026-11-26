"""Audit known-by-decision coverage of the local Shenwan history extract."""
import argparse
import json
from pathlib import Path

import pandas as pd

from build_dataset_snapshot import TZ, sha256


def read_events(path):
    rows = pd.read_excel(path, dtype=str)
    rows = rows.rename(columns={'股票代码': 'code', '计入日期': 'effective',
                                '行业代码': 'industry', '更新日期': 'updated'})
    rows = rows[['code', 'effective', 'industry', 'updated']].copy()
    if rows.isna().any().any() or not rows.code.str.fullmatch(r'\d{6}').all():
        raise ValueError('invalid Shenwan event data')
    rows['effective_at'] = pd.to_datetime(rows.effective).dt.tz_localize(TZ)
    rows['vendor_updated_at'] = pd.to_datetime(rows.updated).dt.tz_localize(TZ)
    rows['available_at'] = rows.effective_at.where(
        rows.effective_at.gt(rows.vendor_updated_at), rows.vendor_updated_at)
    if rows.duplicated(['code', 'effective_at']).any():
        raise ValueError('ambiguous revisions for one industry effective date')
    rows['industry_l1'] = rows.industry.str[:2]
    return rows.drop(columns=['effective', 'updated'])


def visible_industries(decisions, events):
    """Select newest effective classification among rows available at the decision."""
    available = decisions[decisions.decision_at.notna()].copy()
    # Sorting by effective date before cummax makes late edits to an older
    # assignment unable to displace a newer already-known assignment.
    ordered = events.sort_values(['code', 'available_at', 'effective_at'])
    newest = ordered.groupby('code', sort=False).effective_at.cummax()
    changes = ordered.loc[ordered.effective_at.eq(newest)].drop_duplicates(
        ['code', 'available_at'], keep='last')
    joined = pd.merge_asof(
        available.sort_values(['decision_at', 'code']),
        changes.sort_values(['available_at', 'code']),
        by='code', left_on='decision_at', right_on='available_at', direction='backward',
    )
    selected = joined.loc[joined.industry_l1.notna()]
    if not (selected.available_at.le(selected.decision_at) &
            selected.effective_at.le(selected.decision_at)).all():
        raise AssertionError('future industry assigned')
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xls', type=Path, default=Path('StockClassifyUse_stock.xls'))
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    events = read_events(args.xls)
    panel = pd.read_parquet(args.snapshot/'weekly.parquet', columns=['date','symbol','observed'])
    sessions = pd.read_parquet(args.snapshot/'sessions.parquet', columns=['date','decision_at'])
    panel['code'] = panel.symbol.str.split('.').str[0]
    if panel.groupby('code').symbol.nunique().gt(1).any():
        raise ValueError('unqualified industry codes are ambiguous for this universe')
    decision_rows = panel.merge(sessions, on='date', validate='many_to_one')
    output = visible_industries(decision_rows, events)
    output['year'] = output.date.dt.year
    output['known'] = output.industry_l1.notna()
    taxonomy = {name: i for i, name in enumerate(sorted(events.industry_l1.unique()))}
    unknown = len(taxonomy)
    output['industry_id'] = output.industry_l1.map(taxonomy).fillna(unknown).astype('int32')
    coverage = output.loc[output.observed].groupby('year').known.agg(['size','sum','mean'])
    staging = args.out.with_name(args.out.name + '.partial')
    staging.mkdir(parents=True)
    events.to_parquet(staging/'industry_events.parquet', index=False)
    output.to_parquet(staging/'industry_asof.parquet', index=False)
    coverage.to_csv(staging/'coverage.csv')
    result = {
        'source': str(args.xls.resolve()), 'source_sha256': sha256(args.xls),
        'snapshot_sha256': sha256(args.snapshot/'manifest.json'),
        'event_rows': len(events), 'scope': 'conservative_vendor_timestamp_diagnostic',
        'industry_vocabulary': taxonomy, 'unknown_industry_id': unknown,
        'oldest_vendor_timestamp': events.vendor_updated_at.min().isoformat(),
        'pre_fit_observed_rows': int(coverage.loc[coverage.index < 2018, 'size'].sum()),
        'pre_fit_industry_known_rows': int(coverage.loc[coverage.index < 2018, 'sum'].sum()),
        'limitations': ['not an archival vintage', 'historical taxonomy and corrections not certified',
                        'local source resolves bare codes only within this bridge universe'],
    }
    (staging/'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    staging.rename(args.out)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
