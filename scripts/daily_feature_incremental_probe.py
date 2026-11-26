"""Zero-training probe: does intra-week daily-bar structure carry information
beyond the Friday weekly bar the model already sees?

For every Friday close (the production anchor) this script builds two feature
sets from the cached daily panel:

- ``base``: everything computable from weekly bars, i.e. the information the
  current 24-feature weekly pipeline already exposes (multi-week momentum,
  weekly volatility/range levels, and the current week bar's shape).
- ``daily``: strictly invisible to any weekly bar - structure of the path
  inside the week (daily realized vol, extreme days, up-day fraction,
  front/back-loaded path, overnight vs intraday split).

Per Friday cross-section it reports each daily feature's raw Spearman IC
against the clipped 5-day forward log return, and its *incremental* IC via
Frisch-Waugh on rank-transformed variables: both the target and the daily
feature are residualised on the base features, then correlated.  Friday
windows do not overlap, so t-stats use Newey-West with lag 5.

Run:  python scripts/daily_feature_incremental_probe.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd

RAW = Path('data/yahoo_500_raw')
UNIVERSE = Path('data/real_500_universe.csv')
NW_LAG = 5
MIN_CS = 200

BASE = ['w_ret1', 'w_ret4', 'w_ret12', 'wvol20', 'whl20', 'hl_w', 'oc_w', 'cp_w']
# Original 7 path features + 12 second-wave candidates:
#   path shape  : d_slope (cumulative-path linear slope), d_conc (quadratic convexity)
#   day extremes: d_mon (Monday close-to-close), d_fri (Friday close-to-close),
#                 d_onx / d_onn (largest / most-negative overnight gap),
#                 d_inx (largest single-day intraday gain)
#   volume-price: d_uamt (turnover share on up days), d_back (back-half turnover
#                 share), d_vwap (close vs week VWAP), d_ami (Amihud illiquidity),
#                 d_pvc (corr of daily return and log turnover within the week)
OLD_DAILY = ['dvol', 'dmax', 'dmin', 'dup', 'dfront', 'd_on', 'd_in']
DAILY = OLD_DAILY + ['d_slope', 'd_conc', 'd_mon', 'd_fri', 'd_onx', 'd_onn',
                     'd_inx', 'd_uamt', 'd_back', 'd_vwap', 'd_ami', 'd_pvc']
# Raw per-day decomposition (Mon..Fri).  Used to answer: after the 27
# hand-crafted columns (8 base + 19 daily), how much linear information is
# left in the untouched daily sequence?  Positive incremental IC here means
# an end-to-end daily encoder (e.g. a Mamba over the daily panel) has room.
PRIMAL = ['on1', 'on2', 'on3', 'on4', 'on5', 'in1', 'in2', 'in3', 'in4', 'in5']


def rank_z(a):
    """Column-wise rank transform, then z-score. Pearson on the result is Spearman."""
    r = pd.DataFrame(a).rank().to_numpy(float)
    return (r - r.mean(0)) / (r.std(0) + 1e-12)


def stock_frame(path, symbol):
    df = pd.read_parquet(path, columns=['date', 'open', 'high', 'low', 'close',
                                        'volume', 'amount'])
    df = df.sort_values('date').reset_index(drop=True)
    if len(df) < 200:
        return df.iloc[0:0]
    c = df['close'].to_numpy(float)
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    v = df['volume'].to_numpy(float)
    amt = df['amount'].to_numpy(float)
    dates = pd.DatetimeIndex(df['date'])
    logc = np.log(np.clip(c, 1e-6, None))
    logo = np.log(np.clip(o, 1e-6, None))
    logh = np.log(np.clip(h, 1e-6, None))
    logl = np.log(np.clip(l, 1e-6, None))
    r = np.diff(logc, prepend=np.nan)          # daily close-to-close
    on = logo - np.concatenate([[np.nan], logc[:-1]])  # overnight gap
    intra = logc - logo                        # intraday move
    is_fri = np.asarray(dates.weekday == 4)
    rows, idx = [], []
    for i in range(130, len(df) - 5):
        if not is_fri[i]:
            continue
        wk = r[i - 4:i + 1]
        if not np.isfinite(wk).all():
            continue
        fwd = logc[i + 5] - logc[i]
        if not np.isfinite(fwd):
            continue
        hi_w, lo_w = h[i - 4:i + 1].max(), l[i - 4:i + 1].min()
        on_w = on[i - 4:i + 1]
        in_w = intra[i - 4:i + 1]
        v_w, amt_w = v[i - 4:i + 1], amt[i - 4:i + 1]
        # Cumulative path from last Friday's close (6 points) for shape features.
        cum = np.concatenate([[0.0], np.cumsum(wk)])
        xs = np.arange(6.0) - 2.5
        slope = float((xs * cum).sum() / (xs * xs).sum())
        A = np.column_stack([np.ones(6), xs, xs * xs])
        conc = float(np.linalg.lstsq(A, cum, rcond=None)[0][2])
        tot_amt = amt_w.sum()
        tot_vol = v_w.sum()
        if np.isfinite(tot_vol) and tot_vol > 0:
            vwap_w = float(tot_amt / tot_vol)
        else:
            vwap_w = float(np.nanmean(c[i - 4:i + 1]))
        ami = np.abs(wk) / np.clip(amt_w, 1e-6, None)
        up_m = wk > 0
        rows.append({
            'w_ret1': logc[i] - logc[i - 5],
            'w_ret4': logc[i] - logc[i - 20],
            'w_ret12': logc[i] - logc[i - 60],
            'wvol20': np.nan,  # filled by rolling below
            'whl20': np.nan,
            'hl_w': logh[i - 4:i + 1].max() - logl[i - 4:i + 1].min(),
            'oc_w': logc[i] - logo[i - 4],
            'cp_w': (c[i] - lo_w) / max(hi_w - lo_w, 1e-9),
            'dvol': wk.std(),
            'dmax': wk.max(),
            'dmin': wk.min(),
            'dup': (wk > 0).mean(),
            'dfront': (wk[0] + wk[1]) - (wk[3] + wk[4]),
            'd_on': np.nansum(on_w),
            'd_in': np.nansum(in_w),
            'on1': on_w[0], 'on2': on_w[1], 'on3': on_w[2],
            'on4': on_w[3], 'on5': on_w[4],
            'in1': in_w[0], 'in2': in_w[1], 'in3': in_w[2],
            'in4': in_w[3], 'in5': in_w[4],
            'd_slope': slope,
            'd_conc': conc,
            'd_mon': wk[0],
            'd_fri': wk[4],
            'd_onx': np.nanmax(on_w),
            'd_onn': np.nanmin(on_w),
            'd_inx': np.nanmax(in_w),
            'd_uamt': amt_w[up_m].sum() / tot_amt if tot_amt > 0 else np.nan,
            'd_back': (amt_w[3] + amt_w[4]) / tot_amt if tot_amt > 0 else np.nan,
            'd_vwap': logc[i] - np.log(max(vwap_w, 1e-6)),
            'd_ami': float(np.nanmean(ami)) if np.isfinite(ami).all() else np.nan,
            'd_pvc': float(np.corrcoef(wk, np.log(np.clip(amt_w, 1.0, None)))[0, 1]),
            'target': float(np.clip(fwd, -0.25, 0.25)),
        })
        idx.append(dates[i])
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    if out.empty:
        return out
    out['wvol20'] = out['w_ret1'].rolling(20, min_periods=16).std()
    out['whl20'] = out['hl_w'].rolling(20, min_periods=16).mean()
    out = out.dropna(subset=BASE + DAILY + ['target'])
    out['symbol'] = symbol
    return out


def nw_t(x):
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    mu = x.mean()
    e = x - mu
    s = (e @ e) / n
    for lag in range(1, NW_LAG + 1):
        s += 2.0 * (1.0 - lag / (NW_LAG + 1)) * (e[lag:] @ e[:-lag]) / n
    return mu, mu / np.sqrt(s / n), n


def main():
    symbols = pd.read_csv(UNIVERSE)['symbol'].tolist()
    frames = []
    for s in symbols:
        p = RAW / f'{s}.parquet'
        if not p.exists():
            continue
        f = stock_frame(p, s)
        if not f.empty:
            frames.append(f)
    panel = pd.concat(frames, ignore_index=False)
    print(f'{len(frames)} stocks, {panel.index.nunique()} Fridays, '
          f'{panel.index.min().date()} .. {panel.index.max().date()}')

    raw_ic = {f: [] for f in DAILY}
    inc_ic = {f: [] for f in DAILY}
    base_ic = {f: [] for f in BASE}
    overlap = {f: {b: [] for b in BASE} for f in DAILY}
    xcorr = {f: {g: [] for g in OLD_DAILY} for f in DAILY if f not in OLD_DAILY}
    primal_raw = {f: [] for f in PRIMAL}
    primal_inc = {f: [] for f in PRIMAL}
    used_dates = []
    for t, cs in panel.groupby(level=0):
        if len(cs) < MIN_CS:
            continue
        cs = cs.dropna(subset=BASE + DAILY + ['target'])
        if len(cs) < MIN_CS:
            continue
        used_dates.append(t)
        y = rank_z(cs['target'].to_numpy(float).reshape(-1, 1))
        Zb = np.hstack([np.ones((len(cs), 1)), rank_z(cs[BASE].to_numpy())])
        Zd = rank_z(cs[DAILY].to_numpy())
        # Frisch-Waugh: residualise target and daily features on the base set.
        beta_y, *_ = np.linalg.lstsq(Zb, y, rcond=None)
        ry = y - Zb @ beta_y
        beta_d, *_ = np.linalg.lstsq(Zb, Zd, rcond=None)
        Rd = Zd - Zb @ beta_d
        yv = y[:, 0]
        ryv = ry[:, 0]
        for j, f in enumerate(BASE):
            base_ic[f].append(float(np.corrcoef(Zb[:, j + 1], yv)[0, 1]))
        for j, f in enumerate(DAILY):
            raw_ic[f].append(float(np.corrcoef(Zd[:, j], yv)[0, 1]))
            inc_ic[f].append(float(np.corrcoef(Rd[:, j], ryv)[0, 1]))
            for k, b in enumerate(BASE):
                overlap[f][b].append(float(np.corrcoef(Zd[:, j], Zb[:, k + 1])[0, 1]))
            if f in xcorr:
                for k, g in enumerate(OLD_DAILY):
                    xcorr[f][g].append(float(np.corrcoef(Zd[:, j], Zd[:, k])[0, 1]))
        # PRIMAL: raw per-day overnight/intraday returns, residualised on the
        # full 27-column hand-crafted set (BASE + DAILY).  Any surviving
        # incremental IC is linear information the hand-crafted features miss.
        Zh = np.hstack([Zb, Zd])
        Zp = rank_z(cs[PRIMAL].to_numpy())
        beta_py, *_ = np.linalg.lstsq(Zh, y, rcond=None)
        rpy = y - Zh @ beta_py
        beta_p, *_ = np.linalg.lstsq(Zh, Zp, rcond=None)
        Rp = Zp - Zh @ beta_p
        for j, f in enumerate(PRIMAL):
            primal_raw[f].append(float(np.corrcoef(Zp[:, j], yv)[0, 1]))
            primal_inc[f].append(float(np.corrcoef(Rp[:, j], rpy[:, 0])[0, 1]))

    def table(cols, label, with_inc):
        print(f'\n--- {label} ---')
        print(f'{"feature":<10}{"rawIC":>9}{"t":>8}{"incIC":>9}{"incT":>8}'
              f'{"max|corr(base)|":>17}')
        for f in cols:
            m1, t1, _ = nw_t(base_ic[f] if f in base_ic else raw_ic[f])
            if with_inc:
                m2, t2, _ = nw_t(inc_ic[f])
                mo = max(abs(np.mean(v)) for v in overlap[f].values())
            else:
                m2 = t2 = mo = float('nan')
            print(f'{f:<10}{m1:>9.4f}{t1:>8.2f}{m2:>9.4f}{t2:>8.2f}{mo:>17.3f}')

    table(BASE, 'base features (weekly-bar information)', with_inc=False)
    table(DAILY, 'daily-only features (intra-week structure)', with_inc=True)

    # Overlap of the 12 new candidates with the 7 first-wave daily features.
    new_daily = [f for f in DAILY if f not in OLD_DAILY]
    print('\n--- corr(new daily, old daily), time-averaged cross-sections ---')
    print(f'{"":<10}' + ''.join(f'{g:>9}' for g in OLD_DAILY))
    for f in new_daily:
        row = ''.join(f'{np.mean(xcorr[f][g]):>9.3f}' for g in OLD_DAILY)
        print(f'{f:<10}{row}')

    # Raw per-day columns AFTER the full hand-crafted set: what is left for an
    # end-to-end daily encoder to learn (linearly)?
    print('\n--- PRIMAL per-day columns, residualised on BASE + DAILY (27 cols) ---')
    print(f'{"feature":<10}{"rawIC":>9}{"t":>8}{"incIC":>9}{"incT":>8}')
    for f in PRIMAL:
        m1, t1, _ = nw_t(primal_raw[f])
        m2, t2, _ = nw_t(primal_inc[f])
        print(f'{f:<10}{m1:>9.4f}{t1:>8.2f}{m2:>9.4f}{t2:>8.2f}')

    # split-half stability for any daily feature with |incT| >= 2
    print('\n--- split-half of incremental IC (H1 < 2020-01-01 <= H2) ---')
    all_dates = np.array(sorted(used_dates))
    vals = {f: pd.Series(v, index=all_dates[:len(v)]) for f, v in inc_ic.items()}
    vals.update({f: pd.Series(v, index=all_dates[:len(v)]) for f, v in primal_inc.items()})
    split = pd.Timestamp('2020-01-01')
    for f, v in vals.items():
        _, t1, _ = nw_t(v[v.index < split])
        _, t2, _ = nw_t(v[v.index >= split])
        flag = ' *' if abs(t1) >= 2 or abs(t2) >= 2 else ''
        print(f'{f:<10} H1 incIC={v[v.index < split].mean():+.4f} (t={t1:+.2f})   '
              f'H2 incIC={v[v.index >= split].mean():+.4f} (t={t2:+.2f}){flag}')


if __name__ == '__main__':
    main()
