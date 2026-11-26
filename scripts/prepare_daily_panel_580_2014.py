"""Build the daily-feature panel for the 580-stock weekly pipeline.

Feeds the gated daily Mamba branch (hierarchy.py): for every symbol the raw
daily bars become six stationary series (close-to-close, overnight, intraday,
high-low range, amount ratio vs its own 20-day mean, intraday close position).
Suspended-day jumps from the shift across missing rows are NaN-ed (|ret|>0.35,
i.e. beyond the 20% daily limit) so the per-symbol forward fill downstream
carries the pre-suspension value instead of a spurious gap return, matching
the weekly pipeline's last-known-value policy.

Writes data/sw_580_daily_features_2014/daily.parquet (date, symbol, 6 features).
Week anchoring and scaling happen in quant_mvp.hierarchy_data.daily_arrays.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

BASE = Path('data/sw_580_observed_features')
OUT = Path('data/sw_580_daily_features_2014')
RAW_DIRS = ['data/sw_file_20/raw', 'data/csi800/raw', 'data/yahoo_500_raw']
END = '2026-09-11'
DAILY_FEATURES = ['d_ret', 'd_on', 'd_in', 'd_hl', 'd_amtr', 'd_cp']
JUMP_LIMIT = 0.35  # log-return cutoff; A-share daily limits are 10/20% (< this)


def raw_path(symbol):
    for folder in RAW_DIRS:
        p = Path(folder) / (symbol + '.parquet')
        if p.exists():
            return p
    raise FileNotFoundError(symbol)


def daily_frame(symbol):
    df = pd.read_parquet(raw_path(symbol))
    df['date'] = pd.to_datetime(df['date'])
    df = df[df.date <= END].sort_values('date').set_index('date')
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        if col not in df:
            raise ValueError(f'{symbol}: missing column {col}')
    px = df['close']
    log_ret = np.log(px / px.shift(1))
    on = np.log(df['open'] / px.shift(1))
    intra = np.log(px / df['open'])
    hl = np.log(df['high'] / df['low'])
    pos_amt = df['amount'].where(df['amount'] > 0)
    amt_ratio = np.log(pos_amt / pos_amt.rolling(20, min_periods=10).mean())
    span = (df['high'] - df['low']).replace(0., np.nan)
    cp = (df['close'] - df['low']) / span
    cp = cp.where((cp >= 0) & (cp <= 1))  # dirty bars put close outside [low, high]
    frame = pd.DataFrame(dict(d_ret=log_ret, d_on=on, d_in=intra,
                              d_hl=hl, d_amtr=amt_ratio, d_cp=cp))
    # Cross-suspension shifts are artifacts, not tradable information.
    for col in ['d_ret', 'd_on', 'd_in', 'd_hl']:
        frame[col] = frame[col].mask(frame[col].abs() > JUMP_LIMIT)
    frame = frame.dropna(subset=['d_ret'], how='all')
    frame['symbol'] = symbol
    return frame.reset_index()


def main():
    if OUT.exists():
        raise FileExistsError('Existing daily panel must be preserved: ' + str(OUT))
    universe = pd.read_csv(BASE / 'universe.csv')
    symbols = sorted(universe.symbol)
    parts = []
    for symbol in symbols:
        parts.append(daily_frame(symbol))
    panel = pd.concat(parts, ignore_index=True)
    panel = panel[['date', 'symbol', *DAILY_FEATURES]]
    panel = panel.sort_values(['date', 'symbol']).reset_index(drop=True)
    OUT.mkdir(parents=True)
    panel.to_parquet(OUT / 'daily.parquet', index=False)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        n_stocks=len(symbols), n_rows=int(len(panel)),
        features=DAILY_FEATURES, jump_limit=JUMP_LIMIT,
        calendar=[str(panel.date.min().date()), str(panel.date.max().date())],
        policy='Per-symbol stationary daily features; cross-suspension log returns '
               f'beyond {JUMP_LIMIT} NaN-ed; weekly pipeline applies global fit on the '
               'train window, per-day cross-sectional z-score and last-known-value fill.',
    ), indent=2), encoding='utf-8')
    print('wrote', OUT, 'rows', len(panel), 'days', panel.date.nunique())
    print(panel[DAILY_FEATURES].describe().round(4).to_string())


if __name__ == '__main__':
    main()
