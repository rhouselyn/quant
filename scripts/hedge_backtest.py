"""Futures-hedge backtest: long book + short index future, and the forced
eligible-only 10-name short book the user asked for (no alpha surgery).

Zero training.  Two questions:
  1. How much market beta does the stock short leg actually hedge, and what is
     left after replacing it with futures?
  2. If we keep shorting 10 names inside the liquid pool regardless of
     margin eligibility (accepting some names are not borrowable), what does
     the official book look like vs the ideal and eligible-only versions?

Futures: CFFEX main continuous contracts via ak.futures_main_sina (IF/IH/IC/IM).
Hedge ratio: weekly OLS beta of the long book vs the future, estimated on a
trailing 26-week window (lagged, no look-ahead), beta clipped to [0, 2].
Futures cost: commission ~0.23bps per side per week + roll spread ignored.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys
import akshare as ak

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import (hold_short_target_backtest,  # noqa: E402
                                 long_only_backtest, performance, prepare_groups)

DEFAULT_DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
FUT = {'IF': 'IF0', 'IH': 'IH0', 'IC': 'IC0', 'IM': 'IM0'}
COMM = 0.23e-4 * 2   # round-trip commission per week, fraction of notional


def load_fut(symbol, start='2020-06-01'):
    df = ak.futures_main_sina(symbol=symbol, start_date=start.replace('-', ''),
                              end_date='20261030')
    df.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'oi', 'settle']
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def book_curve(run, kind='long', eligible=None):
    """Official curves; `eligible` restricts the short pool to margin names."""
    pred = pd.read_parquet(ROOT / 'outputs' / run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    weekly = pd.read_parquet(DEFAULT_DATA)
    weekly['date'] = pd.to_datetime(weekly['date'])
    if kind == 'long':
        curve, met = long_only_backtest(pred, 20, 10.0, 52)
        return curve.set_index('date')[['long_net_return', 'benchmark_net_return']], met
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'],
                   how='left').dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    pool = m[m.q.isin([4, 5])]
    if eligible is not None:
        pool = pool[pool.symbol.str.split('.').str[0].isin(eligible)]
    if len(pool) < 40:
        raise ValueError('pool too small')
    curve, met = hold_short_target_backtest(pool, 10, 100, 10.0,
                                            groups=prepare_groups(pool))
    return curve.set_index('date')[['short_net_return']], met


def load_eligibility():
    el = {}
    for f in (ROOT / 'data/margin_eligibility').glob('*Q*.json'):
        el[f.stem] = set(json.loads(f.read_text(encoding='utf-8'))['rz'])
    return el


def hedge_stats(long_r, hedge_r, window=26):
    """Weekly hedged return with trailing OLS beta on the past `window` weeks."""
    df = pd.concat([long_r.rename('L'), hedge_r.rename('H')], axis=1).dropna()
    betas = []
    for i in range(len(df)):
        if i < window:
            betas.append(np.nan)
        else:
            w = df.iloc[i - window:i]
            var = w.H.var(ddof=1)
            betas.append(float(w.L.cov(w.H) / var) if var > 1e-12 else 0.0)
    df['beta'] = betas
    df['beta'] = df.beta.clip(0, 2).ffill().fillna(1.0)
    df['hedged'] = df.L - df.beta * df.H
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='merge_abl2000_base_3seed')
    args = ap.parse_args()
    out = {}

    # ---------- legs ----------
    long_curve, long_met = book_curve(args.run, 'long')
    long_r = long_curve['long_net_return']
    short_curve, short_met = book_curve(args.run, 'short')
    short_r = short_curve['short_net_return']
    el = load_eligibility()
    elig_by_date = {d: el.get(str(pd.Timestamp(d).to_period('Q')), set())
                    for d in sorted(m['date'].unique())} if False else None
    weekly = pd.read_parquet(DEFAULT_DATA)
    weekly['date'] = pd.to_datetime(weekly['date'])
    pred = pd.read_parquet(ROOT / 'outputs' / args.run / 'predictions.parquet')
    pred['date'] = pd.to_datetime(pred['date'])
    m = pred.merge(weekly[['date', 'symbol', 'amount']], on=['date', 'symbol'],
                   how='left').dropna(subset=['amount'])
    m['apct'] = m.groupby('date').amount.rank(pct=True)
    m['q'] = np.ceil(m.apct * 5).clip(1, 5).astype(int)
    short_pool = m[m.q.isin([4, 5])]
    elig_short_curve, elig_short_met = book_curve(
        args.run, 'short',
        eligible=None)  # placeholder, replaced below
    # eligible-only short via per-week filtering (re-run with cached lists)
    keep = []
    for d, g in short_pool.groupby('date'):
        rz = el.get(str(pd.Timestamp(d).to_period('Q')), set())
        g2 = g[g.symbol.str.split('.').str[0].isin(rz)]
        if len(g2) >= 40:
            keep.append(g2)
    short_el_pool = pd.concat(keep)
    curve_e, met_e = hold_short_target_backtest(
        short_el_pool[['date', 'symbol', 'score', 'realized_return']],
        10, 100, 10.0, groups=prepare_groups(short_el_pool))
    short_el_r = curve_e.set_index('date')['short_net_return']

    out['legs'] = {
        'long_global': dict(ann=long_met['net']['annualized_return'],
                            sharpe=long_met['net']['sharpe'],
                            mdd=long_met['net']['max_drawdown'],
                            weeks=long_met['periods']),
        'short_liquid': dict(ann=short_met['net']['annualized_return'],
                             sharpe=short_met['net']['sharpe'],
                             mdd=short_met['net']['max_drawdown']),
        'short_liquid_eligible': dict(ann=met_e['net']['annualized_return'],
                                      sharpe=met_e['net']['sharpe'],
                                      mdd=met_e['net']['max_drawdown'],
                                      weeks=met_e['periods']),
    }

    # ---------- combined 50/50 books ----------
    def combine(a, b, name, extra_cost=0.0):
        j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
        r = (j.a + j.b) / 2 - extra_cost
        p = performance(r)
        out[name] = dict(ann=p['annualized_return'], sharpe=p['sharpe'],
                         mdd=p['max_drawdown'], weeks=len(j))
        return j

    combine(long_r, short_r, 'combo_full_short')
    combine(long_r, short_el_r, 'combo_eligible_short')

    # ---------- futures hedge ----------
    import akshare as ak
    fut_week = {}
    for name, sym in FUT.items():
        try:
            f = load_fut(sym)
            w = f.close.resample('W-FRI').last().pct_change()
            fut_week[name] = w
        except Exception as e:
            print(f'{name} futures load failed: {e}')
    fut_df = pd.DataFrame(fut_week)
    bench = long_curve['benchmark_net_return']  # noqa: F841 (kept for reference)
    corr = {}
    for name in fut_df.columns:
        j = pd.concat([long_r.rename('L'), fut_df[name].rename('F')], axis=1).dropna()
        corr[name] = float(j.L.corr(j.F))
    out['futures_corr_with_long_book'] = corr
    for name in fut_df.columns:
        h = hedge_stats(long_r, fut_df[name])
        j = h.dropna()
        p = performance(j.hedged)
        # + short future funding drag ignored; commission applied
        p_hedged = performance(j.hedged - COMM)
        out[f'hedge_{name}'] = dict(ann=p_hedged['annualized_return'],
                                    sharpe=p_hedged['sharpe'],
                                    mdd=p_hedged['max_drawdown'],
                                    mean_beta=float(j.beta.mean()),
                                    weeks=len(j))

    # ---------- forced 10-name short ignoring eligibility ----------
    # The official liquid short book (short_liquid) IS the forced version: it
    # picks bottom-10 in q4/q5 regardless of margin eligibility.  Report what
    # fraction of it is borrowable per week as the practical haircut.
    cov = pd.read_csv(ROOT / 'data/margin_eligibility/short_coverage_by_week.csv',
                      parse_dates=['date']).set_index('date')
    frac = float(cov.covered.mean())
    out['forced_short_coverage'] = frac
    # haircut scenario: scale short leg alpha by coverage
    j = pd.concat([long_r.rename('a'), short_r.rename('b')], axis=1).dropna()
    full = (j.a + j.b) / 2
    hair = (j.a + j.b * (2 * frac - 1) / 2) / 1  # keep long leg, scale short alpha
    hair = j.a + (j.b * frac)  # short leg alpha scaled by borrowable fraction? not exact
    # cleaner: weekly short return = covered part keeps its return, uncovered part earns 0
    # approximate: short_leg_return_scaled = b * frac + 0 * (1-frac) + borrow cost on covered part
    scaled_short = short_r * frac
    combine(long_r, scaled_short, 'combo_coverage_scaled')

    print(json.dumps(out, indent=1, default=float))
    (ROOT / 'outputs' / 'futures_hedge_report.json').write_text(
        json.dumps(out, indent=1, default=float), encoding='utf-8')
    print('wrote outputs/futures_hedge_report.json')


if __name__ == '__main__':
    main()
