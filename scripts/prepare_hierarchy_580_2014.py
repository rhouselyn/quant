"""Extend the 580-stock weekly panel back to 2014-01-03 (raw history start).

Same universe, same raw daily sources, same feature/label policy as
prepare_hierarchy_580.py — only the calendar is lengthened (520 -> ~662 weeks).
Writes to a NEW directory; the existing data/sw_580_observed_features is left
untouched. On the overlapping window (>= 2016-09-30) every OHLCV bar, feature
and target must match the existing dataset exactly; the script asserts this.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.data import FEATURES, aggregate_weekly  # noqa: E402
from quant_mvp.hierarchy_data import align_observed_features, market_features  # noqa: E402

BASE = Path('data/sw_580_observed_features')
OUT = Path('data/sw_580_observed_features_2014')
RAW_DIRS = ['data/sw_file_20/raw', 'data/csi800/raw', 'data/yahoo_500_raw']
START, END = '2014-01-03', '2026-09-11'


def raw_path(symbol):
    for folder in RAW_DIRS:
        p = Path(folder) / (symbol + '.parquet')
        if p.exists():
            return p
    raise FileNotFoundError(symbol)


def main():
    if OUT.exists():
        raise FileExistsError('Existing prepared data must be preserved: ' + str(OUT))
    universe = pd.read_csv(BASE / 'universe.csv')
    symbols = sorted(universe.symbol)
    calendar = pd.date_range(START, END, freq='W-FRI')
    old = pd.read_parquet(BASE / 'weekly.parquet')
    old['date'] = pd.to_datetime(old['date'])
    overlap = calendar.intersection(pd.DatetimeIndex(old.date.unique()))
    # Features must be usable by the validation window of the 60/20/20 split.
    cal_valid_start = calendar[int(round(0.6 * len(calendar)))]

    parts, audits = [], []
    for symbol in symbols:
        daily = pd.read_parquet(raw_path(symbol))
        daily['date'] = pd.to_datetime(daily['date'])
        daily = daily[daily.date <= calendar[-1]]
        weekly = aggregate_weekly(daily)
        w = weekly.set_index('date').reindex(calendar)
        feats = align_observed_features(weekly, calendar)
        close = w['close']
        frame = pd.DataFrame(dict(
            date=calendar, symbol=symbol,
            open=w['open'].to_numpy(), high=w['high'].to_numpy(),
            low=w['low'].to_numpy(), close=close.to_numpy(),
            volume=w['volume'].to_numpy(), amount=w['amount'].to_numpy(),
        )).set_index('date')
        frame[FEATURES] = feats
        frame['target'] = np.log(close.shift(-1) / close).to_numpy()
        frame['observed'] = (close.notna() & w['volume'].gt(0)).to_numpy()
        parts.append(frame.reset_index())
        audits.append(dict(symbol=symbol, raw_path=str(raw_path(symbol)),
                           history_start=str(weekly.date.min().date()),
                           n_observed=int(frame['observed'].sum())))
    panel = pd.concat(parts, ignore_index=True)
    panel['frequency'] = 'weekly'
    panel = panel[['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount',
                   *FEATURES, 'target', 'frequency', 'observed']]
    assert panel.shape[0] == len(symbols) * len(calendar), panel.shape
    assert panel.symbol.nunique() == len(symbols)

    # Overlap-window consistency with the existing 520-week dataset.
    a = panel[panel.date.isin(overlap)].set_index(['symbol', 'date']).sort_index()
    b = old[old.date.isin(overlap)].set_index(['symbol', 'date']).sort_index()
    b = b.reindex(a.index)
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount'] + FEATURES + ['target']:
        np.testing.assert_allclose(a[col], b[col], equal_nan=True, rtol=1e-6, atol=1e-8,
                                   err_msg=f'overlap mismatch in {col}')
    for sym in symbols:
        v = a.loc[sym]
        vv = v.loc[v.index >= cal_valid_start]
        assert vv.loc[vv.observed, FEATURES].notna().all().all(), sym

    OUT.mkdir(parents=True)
    panel.to_parquet(OUT / 'weekly.parquet', index=False)
    market_features(panel).rename_axis('date').reset_index().to_csv(
        OUT / 'market_features.csv', index=False)
    shutil.copy2(BASE / 'universe.csv', OUT / 'universe.csv')
    pd.DataFrame(audits).to_csv(OUT / 'history_audit.csv', index=False)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        base=str(BASE), source_raw=RAW_DIRS, n_stocks=len(symbols),
        n_weeks=len(calendar), calendar_start=str(calendar[0].date()),
        calendar_end=str(calendar[-1].date()),
        sha256=hashlib.sha256((OUT / 'weekly.parquet').read_bytes()).hexdigest(),
        policy='Same features/targets as prepare_hierarchy_580.py, longer Friday calendar; '
               'rolling windows count observed weeks only; closed weeks carry past features; '
               'targets never filled. Overlap window verified identical to the 520-week dataset.'
    ), indent=2), encoding='utf-8')
    print('wrote', OUT, 'weeks', len(calendar), 'rows', panel.shape[0])
    print('coverage by year (mean observed names/week):')
    cov = panel.groupby(panel.date.dt.year)['observed'].mean().round(1)
    print(cov.to_string())


if __name__ == '__main__':
    main()
