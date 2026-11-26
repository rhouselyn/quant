"""Record whether each weekly open occurred on the market's first session."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    parts = []
    for path in sorted(args.raw_dir.glob('*.parquet')):
        frame = pd.read_parquet(path, columns=['date', 'symbol', 'open', 'volume'])
        frame = frame.loc[frame.open.gt(0) & frame.volume.gt(0)].copy()
        frame['date'] = pd.to_datetime(frame.date)
        frame['week'] = frame.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
        parts.append(frame.groupby(['week', 'symbol'], as_index=False).date.min())
    first = pd.concat(parts, ignore_index=True)
    first['market_date'] = first.groupby('week').date.transform('min')
    first['on_first_session'] = first.date.eq(first.market_date)
    if first.duplicated(['week', 'symbol']).any():
        raise ValueError('duplicate first-session observations')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    first.to_parquet(args.out, index=False)
    print(f'{len(first)} stock-weeks -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
