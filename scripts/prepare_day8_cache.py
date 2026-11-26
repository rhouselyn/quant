"""Build causal daily inputs aligned to the canonical weekly stock panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weekly', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    weekly = pd.read_parquet(args.weekly, columns=['date', 'symbol'])
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(weekly.date).unique()))
    symbols = sorted(weekly.symbol.unique())
    parts = []
    for symbol in symbols:
        daily = pd.read_parquet(args.raw_dir / f'{symbol}.parquet')
        daily['date'] = pd.to_datetime(daily.date)
        daily = daily.loc[daily.date <= dates[-1]].sort_values('date')
        daily = daily.loc[(daily.open > 0) & (daily.close > 0) & (daily.high > 0)
                          & (daily.low > 0) & (daily.amount > 0) & (daily.volume > 0)].copy()
        prev_close = daily.close.shift(1)
        median_amount = daily.amount.shift(1).rolling(20, min_periods=20).median()
        daily['on'] = np.log(daily.open / prev_close)
        daily['intraday'] = np.log(daily.close / daily.open)
        daily['range'] = np.log(daily.high / daily.low)
        daily['amount_rel'] = np.log(daily.amount / median_amount)
        daily['gap'] = daily.date.diff().dt.days
        daily['week'] = daily.date.dt.to_period('W-FRI').dt.end_time.dt.normalize()
        parts.append(daily[['date','symbol','week','on','intraday','range','amount_rel','gap']])
    frame = pd.concat(parts, ignore_index=True)
    sessions = frame[['week','date']].drop_duplicates().sort_values(['week','date'])
    sessions['slot'] = sessions.groupby('week').cumcount()
    if sessions.slot.max() >= 5:
        raise ValueError('market week has more than five sessions')
    frame = frame.merge(sessions, on=['week','date'], validate='many_to_one')
    frame = frame.dropna(subset=['on','intraday','range','amount_rel','gap'])
    frame['slot_feature'] = frame.slot.astype(float) / 4
    fields = ['on','intraday','range','amount_rel','gap','slot_feature']
    values = frame[fields].to_numpy(dtype=np.float32)
    fit = frame.week.lt(pd.Timestamp('2018-01-05')).to_numpy()
    mean = values[fit].mean(0)
    std = values[fit].std(0) + 1e-6
    values = np.clip((values-mean)/std, -6, 6)
    week_idx = dates.get_indexer(pd.DatetimeIndex(frame.week))
    stock_idx = pd.Index(symbols).get_indexer(frame.symbol)
    ok = (week_idx >= 0) & (stock_idx >= 0)
    x = np.zeros((len(dates),len(symbols),5,6), dtype=np.float32)
    mask = np.zeros((len(dates),len(symbols),5), dtype=bool)
    indices = (week_idx[ok], stock_idx[ok], frame.slot.to_numpy()[ok])
    x[indices] = values[ok]
    mask[indices] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, x=x, mask=mask, dates=dates.to_numpy(),
                        symbols=np.asarray(symbols), mean=mean, std=std)
    print(f'{mask.sum()} observed stock sessions -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
