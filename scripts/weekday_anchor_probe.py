"""Compare weekday anchors (Mon..Fri) for the weekly cycle without retraining.

For every traded weekday, a snapshot is taken at that day's close, held for
exactly five trading days, and evaluated both as information (cross-sectional
Spearman RankIC per feature) and tradability (equal-weight long top 20% and
long-short spread).  Windows that share an anchor never overlap, so anchors
are directly comparable and no trained model is required.

Run:  python scripts/weekday_anchor_probe.py
Outputs tmp_cache/weekday_anchor_probe.csv and a console summary table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd

RAW = Path('data/yahoo_500_raw')
UNIVERSE = Path('data/real_500_universe.csv')
OUT = Path('tmp_cache/weekday_anchor_probe.csv')
WEEKDAYS = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri'}
FEATURES = ['mom5', 'mom20', 'mom60', 'vol20', 'hl20', 'vchg20']


def feature_rows(path, symbol):
    """Snapshot features at every traded day plus the 5-day forward log return."""
    df = pd.read_parquet(path, columns=['date', 'open', 'high', 'low',
                                        'close', 'volume'])
    df = df.sort_values('date').reset_index(drop=True)
    if len(df) < 80:
        return df.iloc[0:0]
    logc = np.log(df['close'].clip(lower=1e-6).to_numpy())
    hl = np.log(df['high'].clip(lower=1e-6) / df['low'].clip(lower=1e-6)).to_numpy()
    lv = np.log1p(df['volume'].clip(lower=0).to_numpy())
    ret = np.diff(logc, prepend=np.nan)
    sd = pd.Series(ret).rolling(20, min_periods=15).std().to_numpy()
    rows_feats, rows_date, rows_idx = [], [], []
    n = len(df)
    for i in range(60, n - 5):
        f = {
            'mom5': logc[i] - logc[i - 5],
            'mom20': logc[i] - logc[i - 20],
            'mom60': logc[i] - logc[i - 60],
            'vol20': sd[i],
            'hl20': hl[i - 19:i + 1].mean(),
            'vchg20': lv[i] - lv[i - 20],
        }
        if not np.isfinite(list(f.values())).all():
            continue
        rows_feats.append(f)
        rows_date.append(df['date'].iloc[i])
        rows_idx.append(i)
    out = pd.DataFrame(rows_feats)
    out.insert(0, 'date', rows_date)
    idx = np.arange(len(rows_date))
    fwd = logc[np.asarray(rows_idx) + 5] - logc[np.asarray(rows_idx)]
    out['target'] = np.clip(fwd, -0.25, 0.25)
    out['symbol'] = symbol
    return out


def main():
    symbols = pd.read_csv(UNIVERSE)['symbol'].tolist()
    frames = [f for f in (feature_rows(RAW / f'{s}.parquet', s) for s in symbols)
              if not f.empty]
    panel = pd.concat(frames, ignore_index=True)
    panel['anchor'] = panel['date'].dt.weekday.map(WEEKDAYS)
    composite = (panel[['mom5', 'mom20', 'mom60']]
                 .groupby(panel['date']).transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
                 .mean(axis=1))
    panel['composite'] = composite

    records = []
    for anchor, sub in panel.groupby('anchor'):
        for date, cs in sub.groupby('date'):
            n = len(cs)
            if n < 60:
                continue
            cs = cs.dropna(subset=['target'])
            rec = {'anchor': anchor, 'date': date, 'n': n,
                   'market': cs['target'].mean()}
            for f in FEATURES:
                rec[f'ic_{f}'] = cs[f].corr(cs['target'], method='spearman')
            rec['ic_composite'] = cs['composite'].corr(cs['target'], method='spearman')
            k = max(1, int(round(n * 0.2)))
            top = cs.nlargest(k, 'composite')['target'].mean()
            bottom = cs.nsmallest(k, 'composite')['target'].mean()
            rec['long_top20'] = top
            rec['long_short'] = top - bottom
            records.append(rec)
    weekly = pd.DataFrame.from_records(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, index=False)

    print(f'\n{len(symbols)} stocks, {len(weekly)} weekly cross-sections\n')
    for stat, label in [('ic_composite', 'RankIC(composite)'),
                        ('long_top20', 'long top20% weekly log ret'),
                        ('long_short', 'long-short spread'),
                        ('market', 'market weekly log ret')]:
        g = weekly.groupby('anchor')[stat].agg(['mean', 'std', 'count'])
        g['t_stat'] = g['mean'] / (g['std'] / np.sqrt(g['count']))
        g['ann_sharpe'] = g['mean'] / g['std'] * np.sqrt(52)
        print(f'--- {label} ---')
        print(g[['mean', 't_stat', 'ann_sharpe']].round(4).to_string(), flush=True)
    print('\nPer-feature mean RankIC by anchor:')
    piv = weekly.groupby('anchor')[[f'ic_{f}' for f in FEATURES]].mean().round(4)
    print(piv.to_string())


if __name__ == '__main__':
    main()
