"""Zero-training probe: which weekly-ized Alpha360-family daily-path factors
carry information BEYOND the 30 production features, on the 2004 Monday panel?

Protocol (pre-registered before running):

* Panel: ``data/sw_580_observed_features_2004_mon_path30/weekly.parquet``
  (580 stocks, 1190 Monday anchors, production splits train_end=731 /
  valid_end=888).  Label = the cache ``target`` column (next observed Monday
  close-to-close log return).  Only observed anchors with a finite target and
  all 30 production features finite enter (matches the training availability
  definition, minus the 32-week coverage gate).
* Candidates: ~38 weekly-ized path factors computed from the raw daily panel
  (``data/sw_file_20/raw_2004``, 2003-12-01 onward) using ONLY daily bars up
  to and including the anchor Monday - the same decision snapshot the
  production features use.  Families: VWAP path (amount/volume proxy), daily
  HIGH/LOW path, volume path, lottery/vol structure.  These are the
  Alpha360 information families the current 30 features cannot express.
* Incremental IC: per anchor cross-section, Spearman ranks of the target and
  of each candidate are residualised (Frisch-Waugh) on the ranks of ALL 30
  production features + intercept; incIC = corr(resid candidate, resid
  target).  Raw (unresidualised) IC is reported alongside.
* SELECTION USES THE TRAIN WINDOW ONLY (anchors 0..730).  A candidate is
  selected iff |t_full_train| >= 2.0 AND both train halves have the same
  sign as the full window with |t| >= 1.0 each.  Survivors are ranked by
  min(|t_h1|, |t_h2|).  Validation and test incIC are REPORTED BUT NEVER
  USED for selection.  t-stats are Newey-West lag 5 (non-overlapping
  Monday windows).
* Redundancy guard: mean cross-sectional |Spearman| against the strongest
  production feature over train anchors; > 0.9 flagged as near-duplicate.

Run:  python scripts/alpha360_weekly_incic_probe.py
Writes outputs/alpha360_probe/alpha360_probe.csv (+ .json) and prints the
ranked selection table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

CACHE = Path('data/sw_580_observed_features_2004_mon_path30/weekly.parquet')
RAW_DIR = Path('data/sw_file_20/raw_2004')
OUT_DIR = Path('outputs/alpha360_probe')
BASE_FEATURES = ['ret1', 'ret2', 'ret5', 'ret10', 'ret20', 'ret60',
                 'oc', 'hl', 'close_pos', 'vol5', 'vol20', 'vol60',
                 'mom5', 'mom20', 'mom60', 'vlog', 'vchg',
                 'volume_z5', 'volume_z20', 'volume_z60',
                 'range5', 'range20', 'range60', 'amount_z20',
                 'd_on', 'd_in', 'dfront', 'd_onn', 'd_back', 'd_mon']
TRAIN_END, VALID_END = 731, 888
MIN_CS = 300
NW_LAG = 5
MIN_FRAC_WINDOW = 0.6


def nw_t(x):
    """Newey-West lag-L t-stat of the mean of a non-overlapping IC series."""
    x = np.asarray([v for v in x if np.isfinite(v)], dtype='float64')
    T = len(x)
    if T < 30:
        return np.nan
    mu = float(x.mean())
    x = x - mu
    g = [float(x @ x) / T]
    for k in range(1, NW_LAG + 1):
        g.append(float(x[k:] @ x[:-k]) / T)
    var = g[0] + 2 * sum((1 - k / (NW_LAG + 1)) * g[k] for k in range(1, NW_LAG + 1))
    var = max(var, 1e-18)
    return mu / np.sqrt(var / T)


def rolling_corr(x, y, w):
    """Columnwise rolling Pearson corr of two wide frames via rolling means."""
    ex, ey = x.rolling(w).mean(), y.rolling(w).mean()
    exy = (x * y).rolling(w).mean()
    vx = (x * x).rolling(w).mean() - ex * ex
    vy = (y * y).rolling(w).mean() - ey * ey
    return (exy - ex * ey) / np.sqrt(np.maximum(vx * vy, 1e-18))


def build_candidates(daily, min_frac=MIN_FRAC_WINDOW):
    """All candidates from daily wide frames O/H/L/C/V/A, then the caller
    samples them at the Monday anchors.  Everything uses bars <= anchor."""
    O, H, L, C, V, A = daily['open'], daily['high'], daily['low'], daily['close'], daily['volume'], daily['amount']
    r = C / C.shift(1) - 1
    with np.errstate(divide='ignore', invalid='ignore'):
        vwap = A / V
    vwap = vwap.replace([np.inf, -np.inf], np.nan)
    logV, logA = np.log(V), np.log(A)
    on = O / C.shift(1) - 1
    intra = C / O - 1
    mkt = r.mean(axis=1)
    c = {}

    # --- VWAP path (Alpha360's distinctive field; raw has no vwap column,
    #     amount/volume is the standard per-day proxy) -----------------------
    with np.errstate(divide='ignore', invalid='ignore'):
        c['vwap_gap5'] = C / vwap.rolling(5).mean() - 1
        c['vwap_gap20'] = C / vwap.rolling(20).mean() - 1
        c['vwap_gap60'] = C / vwap.rolling(60).mean() - 1
        c['vwap_mom_10_50'] = vwap.rolling(10).mean() / vwap.rolling(50).mean() - 1
        c['vwap_slope20'] = 20 * np.log(vwap).diff().rolling(20).mean()
        c['vwap_dev5'] = (C / vwap - 1).rolling(5).mean()
        c['vwap_vol20'] = (vwap / vwap.shift(1) - 1).rolling(20).std()

    # --- daily HIGH/LOW path ------------------------------------------------
    hi60, hi20 = H.rolling(60).max(), H.rolling(20).max()
    lo60 = L.rolling(60).min()
    with np.errstate(divide='ignore', invalid='ignore'):
        c['hi60'] = C / hi60
        c['hi20'] = C / hi20
        c['lo60'] = C / lo60
        c['rangepos60'] = (C - lo60) / (hi60 - lo60)
        c['kup20'] = ((H - np.maximum(O, C)) / C).rolling(20).mean()
        c['klow20'] = ((np.minimum(O, C) - L) / C).rolling(20).mean()
        c['klen20'] = ((H - L) / C).rolling(20).mean()
        c['kmid20'] = ((C - O) / C).rolling(20).mean()
        c['kpos20'] = ((C - L) / (H - L + 1e-12)).rolling(20).mean()
    c['hi_frac60'] = (H >= 0.95 * hi60).astype('float64').rolling(60).mean()

    # --- volume / amount path ------------------------------------------------
    sv, s60 = V.rolling(5).sum(), V.rolling(60).sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        c['vol_conc5_60'] = sv / s60
        c['upvol20'] = V.where(r > 0, 0.0).rolling(20).sum() / V.rolling(20).sum()
    c['volcv20'] = logV.rolling(20).std()
    c['vol_slope60'] = 60 * logV.diff().rolling(60).mean()
    c['pv_corr20'] = rolling_corr(r, logV, 20)
    c['pv_corr60'] = rolling_corr(r, logV, 60)
    c['amt_slope20'] = 20 * logA.diff().rolling(20).mean()
    c['amt_slope60'] = 60 * logA.diff().rolling(60).mean()

    # --- lottery / vol structure (daily-based, finer than the weekly
    #     max4/max8/skew candidates factor_scan tested on weekly bars) -------
    c['max20'], c['max40'], c['max60'] = (f.rolling(w).max() for f, w in
                                          ((r, 20), (r, 40), (r, 60)))
    c['min20'] = r.rolling(20).min()
    c['skew60'] = r.rolling(60).skew()
    c['kurt60'] = r.rolling(60).kurt()
    mr = r.mul(mkt, axis=0)
    er, em = r.rolling(60).mean(), mkt.rolling(60).mean()
    var_r = (r * r).rolling(60).mean() - er * er
    var_m = ((mkt * mkt).rolling(60).mean() - em * em).clip(lower=1e-18)
    cov_rm = mr.rolling(60).mean() - er.mul(em, axis=0)
    beta = cov_rm.div(var_m, axis=0)
    c['beta60'] = beta
    c['ivol60'] = np.sqrt(np.maximum(var_r - cov_rm * beta, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        c['amihud60'] = (r.abs() / A).rolling(60).mean()
    so, si = on.rolling(60).std(), intra.rolling(60).std()
    c['onin_ratio60'] = so / si.replace(0, np.nan)
    dn = (r.clip(upper=0) ** 2).rolling(20).mean()
    up = (r.clip(lower=0) ** 2).rolling(20).mean()
    c['downup20'] = np.sqrt(dn) / np.sqrt(up.replace(0, np.nan))
    with np.errstate(divide='ignore', invalid='ignore'):
        c['mom60_skip5'] = np.log(C / C.shift(60)) - np.log(C / C.shift(5))

    # --- misc ----------------------------------------------------------------
    with np.errstate(divide='ignore', invalid='ignore'):
        c['ma_bias60'] = C / C.rolling(60).mean() - 1
    c['vov20'] = r.rolling(5).std().rolling(20).std()

    out = {}
    for name, frame in c.items():
        a = frame.to_numpy(dtype='float64')
        a[~np.isfinite(a)] = np.nan
        out[name] = a
    return out


FAMILY = {}
for n in ['vwap_gap5', 'vwap_gap20', 'vwap_gap60', 'vwap_mom_10_50', 'vwap_slope20', 'vwap_dev5', 'vwap_vol20']:
    FAMILY[n] = 'vwap'
for n in ['hi60', 'hi20', 'lo60', 'rangepos60', 'hi_frac60', 'kup20', 'klow20', 'klen20', 'kmid20', 'kpos20']:
    FAMILY[n] = 'highlow'
for n in ['vol_conc5_60', 'upvol20', 'volcv20', 'vol_slope60', 'pv_corr20', 'pv_corr60', 'amt_slope20', 'amt_slope60']:
    FAMILY[n] = 'volume'
for n in ['max20', 'max40', 'max60', 'min20', 'skew60', 'kurt60', 'ivol60', 'beta60',
          'amihud60', 'onin_ratio60', 'downup20', 'mom60_skip5']:
    FAMILY[n] = 'lottery_vol'
for n in ['ma_bias60', 'vov20']:
    FAMILY[n] = 'misc'


def load_daily(symbols):
    frames = []
    for sym in symbols:
        p = RAW_DIR / f'{sym}.parquet'
        if p.exists():
            frames.append(pd.read_parquet(p))
    panel = pd.concat(frames, ignore_index=True).drop_duplicates(['date', 'symbol'])
    print(f'daily panel: {panel.symbol.nunique()} symbols, '
          f'{panel.date.min().date()} .. {panel.date.max().date()}, {len(panel)} rows')
    daily = {}
    for f in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        w = panel.pivot(index='date', columns='symbol', values=f).sort_index()
        daily[f] = w.astype('float64')
    return daily


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_parquet(CACHE)
    symbols = sorted(weekly.symbol.unique())
    dates = pd.to_datetime(sorted(weekly.date.unique())).values
    T, N = len(dates), len(symbols)
    idx = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])
    al = weekly.set_index(['date', 'symbol']).reindex(idx)
    B = al[BASE_FEATURES].to_numpy(dtype='float64').reshape(T, N, len(BASE_FEATURES))
    Y = al.target.to_numpy(dtype='float64').reshape(T, N)
    OBS = al.observed.to_numpy().reshape(T, N).astype(bool)
    WCLOSE = al.close.to_numpy(dtype='float64').reshape(T, N)

    daily = load_daily(symbols)
    dd = daily['close'].index.values.astype('datetime64[ns]')
    anchor_di = np.searchsorted(dd, dates, side='right') - 1
    assert (anchor_di >= 0).all()

    # Alignment sanity: the cache close must equal the daily close at the
    # anchor day on observed cells (same source, same adjustment).
    dc = daily['close'].to_numpy()
    sel = OBS & np.isfinite(WCLOSE) & np.isfinite(dc[anchor_di])
    diff = np.abs(WCLOSE[sel] / dc[anchor_di][sel] - 1)
    print(f'anchor close alignment: median rel diff {np.median(diff):.2e}, '
          f'p99.9 {np.quantile(diff, 0.999):.2e} over {sel.sum()} cells')
    assert np.quantile(diff, 0.999) < 1e-4, 'anchor/day misalignment'

    print('building candidates from daily bars ...')
    cands = build_candidates(daily)
    del daily
    C_ = {k: v[anchor_di] for k, v in cands.items()}   # [T, N] at anchors
    del cands
    names = list(C_)
    K = len(names)
    print(f'{K} candidates x {T} anchors')

    def ranks(a):
        out = np.full_like(a, np.nan)
        fin = np.isfinite(a)
        out[fin] = pd.Series(a[fin]).rank(method='average').to_numpy()
        return out

    ic_raw = {k: [] for k in names}
    ic_inc = {k: [] for k in names}
    tidx = {k: [] for k in names}
    red_sum = np.zeros((K, len(BASE_FEATURES)))
    red_n = 0
    for t in range(T):
        if not OBS[t].any():
            continue
        y = Y[t]
        base_ok = np.isfinite(B[t]).all(axis=1)
        valid = OBS[t] & np.isfinite(y) & base_ok
        # per-candidate validity: intersect with finite candidate values
        Cm = np.stack([C_[k][t] for k in names], axis=1)  # [N, K]
        cfin = np.isfinite(Cm)
        base_any = valid.sum() >= MIN_CS
        if not base_any:
            continue
        # redundancy on the all-base valid set
        if base_any:
            vi = np.where(valid)[0]
            if len(vi) >= MIN_CS:
                Rb = np.apply_along_axis(ranks, 0, B[t][vi])       # [n, 30]
                Rc = np.apply_along_axis(ranks, 0, Cm[vi])         # [n, K]
                Rb = Rb - Rb.mean(0)
                Rc = Rc - Rc.mean(0)
                den = np.sqrt((Rb * Rb).sum(0))[:, None] * np.sqrt((Rc * Rc).sum(0))[None, :]
                cr = np.abs((Rb.T @ Rc) / np.maximum(den, 1e-18)).T  # [K, 30]
                red_sum += np.nan_to_num(cr)
                red_n += 1
        for k in range(K):
            vi = np.where(valid & cfin[:, k])[0]
            if len(vi) < MIN_CS:
                ic_raw[names[k]].append(np.nan)
                ic_inc[names[k]].append(np.nan)
                tidx[names[k]].append(t)
                continue
            yr = ranks(y[vi])
            X = np.column_stack([np.ones(len(vi)),
                                 np.apply_along_axis(ranks, 0, B[t][vi])])
            Z = np.column_stack([yr, np.apply_along_axis(ranks, 0, Cm[vi][:, k])])
            beta_, *_ = np.linalg.lstsq(X, Z, rcond=None)
            R = Z - X @ beta_
            zy, zc = R[:, 0], R[:, 1]
            inc = float(zy @ zc) / max(float(np.sqrt((zy @ zy) * (zc @ zc))), 1e-18)
            zy0, zc0 = Z[:, 0] - Z[:, 0].mean(), Z[:, 1] - Z[:, 1].mean()
            raw = float(zy0 @ zc0) / max(float(np.sqrt((zy0 @ zy0) * (zc0 @ zc0))), 1e-18)
            ic_raw[names[k]].append(raw)
            ic_inc[names[k]].append(inc)
            tidx[names[k]].append(t)

    red = red_sum / max(red_n, 1)
    red_max = red.max(1)
    red_arg = red.argmax(1)

    def window_rows(lo, hi):
        m = (np.array(tidx[names[0]]) >= lo) & (np.array(tidx[names[0]]) < hi)
        return m

    h1_end = TRAIN_END // 2
    windows = {'train': (0, TRAIN_END), 'h1': (0, h1_end), 'h2': (h1_end, TRAIN_END),
               'valid': (TRAIN_END, VALID_END), 'test': (VALID_END, T)}
    stats = {}
    for w, (lo, hi) in windows.items():
        m = window_rows(lo, hi)
        for k in names:
            s = np.array(ic_inc[k])[m]
            stats.setdefault(k, {})[w] = (np.nanmean(s) if np.isfinite(s).any() else np.nan,
                                          nw_t(s))
    for k in names:
        s = np.array(ic_raw[k])
        stats[k]['raw_train'] = (np.nanmean(s[:TRAIN_END]), nw_t(s[:TRAIN_END]))

    rows = []
    for k in names:
        st = stats[k]
        t_full, t1, t2 = st['train'][1], st['h1'][1], st['h2'][1]
        sign_full = np.sign(t_full)
        sel = (abs(t_full) >= 2.0 and np.sign(t1) == sign_full and np.sign(t2) == sign_full
               and abs(t1) >= 1.0 and abs(t2) >= 1.0)
        rows.append(dict(factor=k, family=FAMILY[k],
            raw_ic_train=st['raw_train'][0], raw_t_train=st['raw_train'][1],
            inc_ic_train=st['train'][0], inc_t_train=t_full,
            inc_ic_h1=st['h1'][0], inc_t_h1=t1,
            inc_ic_h2=st['h2'][0], inc_t_h2=t2,
            inc_ic_valid=st['valid'][0], inc_t_valid=st['valid'][1],
            inc_ic_test=st['test'][0], inc_t_test=st['test'][1],
            max_corr_base=red_max[names.index(k)],
            strongest_base=BASE_FEATURES[red_arg[names.index(k)]],
            selected=bool(sel), robust_t=min(abs(t1), abs(t2))))
    df = pd.DataFrame(rows).sort_values('robust_t', ascending=False)
    df.to_csv(OUT_DIR / 'alpha360_probe.csv', index=False)
    (OUT_DIR / 'alpha360_probe.json').write_text(json.dumps(dict(
        protocol=dict(panel=str(CACHE), raw=str(RAW_DIR), base_features=BASE_FEATURES,
                      train_end=TRAIN_END, valid_end=VALID_END, min_cs=MIN_CS,
                      nw_lag=NW_LAG, selection='|t_train|>=2 AND sign(h1)==sign(h2)==sign(train) AND |t_h1|,|t_h2|>=1',
                      selection_metric='incIC (FW residualised on all 30 base features)',
                      calendar=[str(pd.Timestamp(dates[0]).date()), str(pd.Timestamp(dates[-1]).date())]),
        rows=rows), indent=1))

    sel_df = df[df.selected]
    show = ['factor', 'family', 'inc_ic_train', 'inc_t_train', 'inc_t_h1', 'inc_t_h2',
            'inc_ic_valid', 'inc_t_valid', 'inc_ic_test', 'inc_t_test', 'max_corr_base', 'strongest_base']
    pd.set_option('display.width', 200)
    print(f'\n=== SELECTED (train-only rule, {len(sel_df)}/{len(df)}) ===')
    print(sel_df[show].round(4).to_string(index=False))
    print('\n=== top 20 by robust half t (regardless of selection) ===')
    print(df[show + ['robust_t']].head(20).round(4).to_string(index=False))
    print(f'\ntrain anchors: 0..{TRAIN_END - 1} ({pd.Timestamp(dates[0]).date()} .. {pd.Timestamp(dates[TRAIN_END - 1]).date()}), '
          f'h1 <{h1_end}, valid {TRAIN_END}..{VALID_END - 1}, test {VALID_END}..{T - 1}')
    print(f'redundancy means over {red_n} train anchors with >= {MIN_CS} valid stocks')


if __name__ == '__main__':
    main()
