"""Build independent second-week labels from common market opening sessions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_labels(weekly, daily):
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(weekly.date).unique()))
    symbols = sorted(weekly.symbol.unique())
    daily = daily.copy()
    daily['date'] = pd.to_datetime(daily.date)
    if 'volume' in daily:
        daily = daily.loc[daily.volume.gt(0)]
    daily['week'] = daily.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
    sessions = daily.groupby('week').date.min()
    first = daily.loc[daily.date.eq(daily.week.map(sessions))]
    if first.duplicated(['week', 'symbol']).any():
        raise ValueError('duplicate daily observations at market open')
    market_weeks = pd.DatetimeIndex(sessions.index).sort_values()
    opens = first.pivot(index='week', columns='symbol', values='open').reindex(
        index=market_weeks, columns=symbols).to_numpy(dtype=float)
    market_open = sessions.reindex(market_weeks).to_numpy()
    rows = []
    for t in range(len(dates) - 3):
        position = market_weeks.searchsorted(dates[t], side='right')
        if dates[t] not in market_weeks or position + 2 >= len(market_weeks):
            continue
        entry, exit_ = opens[position + 1], opens[position + 2]
        valid = np.isfinite(entry) & np.isfinite(exit_) & (entry > 0) & (exit_ > 0)
        returns = np.full(len(symbols), np.nan)
        returns[valid] = np.log(exit_[valid] / entry[valid])
        rows.append(pd.DataFrame(dict(date=dates[t], symbol=symbols,
            entry_at=market_open[position + 1], exit_at=market_open[position + 2],
            label_available_at=market_open[position + 2], ret=returns, valid=valid)))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weekly', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    weekly = pd.read_parquet(args.weekly, columns=['date', 'symbol'])
    cutoff = pd.to_datetime(weekly.date).max()
    parts = []
    for symbol in sorted(weekly.symbol.unique()):
        daily = pd.read_parquet(args.raw_dir / f'{symbol}.parquet', columns=['date', 'symbol', 'open', 'volume'])
        parts.append(daily.loc[pd.to_datetime(daily.date) <= cutoff])
    result = build_labels(weekly, pd.concat(parts, ignore_index=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    result.to_parquet(args.out, index=False)
    print(f'{len(result)} labels, {result.valid.sum()} valid -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
