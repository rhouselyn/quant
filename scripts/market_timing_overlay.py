"""Market-timing overlay on the baseline stack (2026-11-06).

Question: tilt the 50/50 long/short blend by a forecast of next week's
580 equal-weight market return, inside a bounded band.

Math
----
Base combo  c = (L+S)/2,  overlay leg  d = L-S = beta*m + u.
With weights (1/2+delta, 1/2-delta) the combo return is c + delta*d.
Mean-variance utility U = E[R] - (gamma/2)Var(R) gives

    delta* = beta*mu / [gamma*(beta^2*sigma_m^2 + sigma_u^2)]

where mu is the forecast of next week's market return *anomaly* (deviation
from its unconditional mean) and gamma = mu_c/sigma_c^2 is the risk aversion
implied by holding the base book at unit scale.  The band is a risk budget:

    delta_max = kappa_risk * sigma_c / sqrt(beta^2*sigma_m^2 + sigma_u^2),

i.e. the overlay's worst-case volatility is kappa_risk times the base vol.
With the validation-window numbers (beta=2.34, sigma_m=22.7%/yr,
sigma_u=18.8%/yr, mu_c=28.1%/yr, sigma_c=10.3%/yr) the slope is
kappa = delta*/mu ~= 14.4 per unit weekly return and kappa_risk=0.5 gives
delta_max ~= 0.09.  We use a deliberately more conservative kappa=10 and
round the band to 0.10.

Forecast: ridge on the six market features already built for the model
(market_ret1/4/12, market_vol20, breadth, activity), rolling 260 weeks,
refit every 13 weeks, alpha=10 on standardised features.  At Friday t the
last fully realised label is for t-2 (the t-1 label needs next Monday's
open), so training stops at t-2.  The forecast anomaly is b'(x_t - x_train),
i.e. the intercept (unconditional mean) is removed: the overlay is a pure
timing bet, not a static long bias.

Costs: moving weight between the two legs trades |d delta| of each leg, so
the weekly charge is 2 * 10bps * |delta_t - delta_{t-1}|.  A futures-overlay
variant (3bps) is reported for reference.

Pre-registered gate (written before reading the test table):
  KEEP if test paired diff >= +2bps/week with NW(5) t >= 1.5, val diff >= 0,
  and the yearly diff is positive in at least 4 of 6 test years.
  KILL otherwise.

Outputs go to outputs/market_timing_overlay/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from quant_mvp.long_only import performance  # noqa: E402

PANEL = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
MARKET = ROOT / 'data/sw_580_observed_features_2000_fri_path30/market_features.csv'
CURVES = {
    'val': ROOT / 'outputs/baseline_stack/combo_curve_val.csv',
    'test': ROOT / 'outputs/baseline_stack/combo_curve_test.csv',
}
OUT = ROOT / 'outputs/market_timing_overlay'
FEATS = ['market_ret1', 'market_ret4', 'market_ret12',
         'market_vol20', 'breadth', 'activity']
KAPPA = 10.0
DELTA_MAX = 0.10
WINDOW = 260
REFIT = 13
ALPHA = 10.0
COST_BPS = 10.0


def load_market():
    """Weekly market features plus the next-week open-to-open market label.

    The label at date t is the equal-weight return from the open of week t+1
    to the open of week t+2, matching the monopen book's execution.  It is
    only fully realised at the open of week t+2, hence the lag-2 rule in the
    walk-forward fit.
    """
    w = pd.read_parquet(PANEL)
    w['date'] = pd.to_datetime(w['date'])
    open_ = w.pivot_table(index='date', columns='symbol', values='open')
    fwd = open_.shift(-2) / open_.shift(-1) - 1
    mkt = fwd.mean(axis=1).where(fwd.notna().sum(axis=1) >= 100)
    mf = pd.read_csv(MARKET, parse_dates=['date']).set_index('date')
    df = mf.join(mkt.rename('fwd')).dropna()
    return df


def ridge_fit(X, y, alpha=ALPHA):
    mu = X.mean(0)
    sd = X.std(0) + 1e-12
    Z = (X - mu) / sd
    ym = y.mean()
    Zc = Z - Z.mean(0)
    b = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T @ (y - ym))
    return b, mu, sd


def walk_forward(df, window=WINDOW, refit=REFIT, lag=2):
    """Rolling-window ridge forecast anomaly, refit every `refit` weeks."""
    rows = []
    coef = None
    for i in range(window + lag, len(df)):
        if coef is None or (i - window - lag) % refit == 0:
            train = df.iloc[i - lag - window:i - lag]
            coef = ridge_fit(train[FEATS].to_numpy(),
                             train.fwd.to_numpy())
        b, mu, sd = coef
        x = (df[FEATS].iloc[i].to_numpy() - mu) / sd
        rows.append(dict(date=df.index[i], forecast=float(b @ x)))
    return pd.DataFrame(rows).set_index('date')


def nw_t(x, lags=5):
    """Newey-West t-stat of the mean of x."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        g = e[l:] @ e[:-l] / n
        s += 2 * (1 - l / (lags + 1)) * g
    return x.mean() / np.sqrt(s / n)


def metrics(r):
    p = performance(np.asarray(r, float), 52)
    return dict(ann=round(p['annualized_return'], 4),
                vol=round(float(np.std(r, ddof=1) * np.sqrt(52)), 4),
                sharpe=round(p['sharpe'], 3),
                mdd=round(p['max_drawdown'], 4))


def yearly(r):
    return (1 + r).groupby(r.index.year).prod() - 1


def backtest(curve, signal, kappa=KAPPA, dmax=DELTA_MAX, cost_bps=COST_BPS):
    df = curve.join(signal, how='left')
    if df.forecast.isna().any():
        raise ValueError('signal missing on curve dates')
    delta = (kappa * df.forecast).clip(-dmax, dmax)
    turn = delta.diff().abs()
    turn.iloc[0] = abs(delta.iloc[0])
    c = (df.long_net_return + df.short_net_return) / 2
    d = df.long_net_return - df.short_net_return
    r = c + delta * d - 2 * cost_bps / 1e4 * turn
    return pd.DataFrame(dict(base=c, overlay=r, delta=delta, turn=turn,
                             long=df.long_net_return, short=df.short_net_return,
                             bench=df.benchmark_net_return)), delta, turn


def decompose(curve):
    """Estimate beta, residual vol and the implied MV slope on one window."""
    L, S, B = curve.long_net_return, curve.short_net_return, curve.benchmark_net_return
    c, d = (L + S) / 2, L - S
    X = np.column_stack([np.ones(len(B)), B])
    b = np.linalg.lstsq(X, d, rcond=None)[0]
    e = d - X @ b
    beta = float(b[1])
    sig_u = float(e.std(ddof=1) * np.sqrt(52))
    sig_m = float(B.std(ddof=1) * np.sqrt(52))
    mu_c = float(c.mean() * 52)
    sig_c = float(c.std(ddof=1) * np.sqrt(52))
    gamma = mu_c / sig_c ** 2
    kappa = beta / (gamma * (beta ** 2 * sig_m ** 2 + sig_u ** 2))
    dmax = 0.5 * sig_c / np.sqrt(beta ** 2 * sig_m ** 2 + sig_u ** 2)
    return dict(beta=round(beta, 3), r2=round(1 - e.var() / d.var(), 3),
                sigma_u=round(sig_u, 4), sigma_m=round(sig_m, 4),
                mu_c=round(mu_c, 4), sigma_c=round(sig_c, 4),
                gamma=round(gamma, 2),
                kappa_mv_annual=round(kappa, 4),
                kappa_mv_weekly=round(kappa * 52, 2),
                delta_max_risk50=round(dmax, 4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_market()
    signal = walk_forward(df)
    signal['fwd'] = df.fwd.reindex(signal.index)
    signal = signal.dropna()

    ic = {}
    curves = {tag: pd.read_csv(path, parse_dates=['date']).set_index('date')
              for tag, path in CURVES.items()}
    for tag in ['val', 'test']:
        s = signal.reindex(curves[tag].index).dropna()
        ic[tag] = dict(corr=round(float(s.forecast.corr(s.fwd)), 4),
                       hit=round(float((np.sign(s.forecast) == np.sign(s.fwd)).mean()), 4),
                       r2=round(float(1 - ((s.fwd - s.forecast) ** 2).mean() / s.fwd.var()), 4),
                       n=int(len(s)))

    dec = {tag: decompose(c) for tag, c in curves.items()}

    summary = dict(
        defined='2026-11-06',
        design=dict(forecast='ridge on 6 market features, rolling 260w, refit 13w, lag 2',
                    kappa=KAPPA, delta_max=DELTA_MAX, cost='2*10bps*|d delta|',
                    band='long weight 1/2+delta, short 1/2-delta; |delta|<=0.10',
                    gate='test paired >= +2bps/wk, NW5 t>=1.5, val >=0, >=4/6 years positive'),
        decomposition=dec, forecast_ic=ic, windows={})

    for tag, curve in curves.items():
        bt, delta, turn = backtest(curve, signal)
        diff = bt.overlay - bt.base
        p_base, p_over = metrics(bt.base), metrics(bt.overlay)
        yr = pd.DataFrame({'base': yearly(bt.base), 'overlay': yearly(bt.overlay)})
        yr['diff'] = yr.overlay - yr.base
        bt.to_csv(OUT / f'curve_{tag}.csv', encoding='utf-8')
        yr.to_csv(OUT / f'yearly_{tag}.csv', encoding='utf-8')
        summary['windows'][tag] = dict(
            weeks=int(len(bt)), base=p_base, overlay=p_over,
            diff_bps=round(float(diff.mean() * 1e4), 2), nw_t=round(float(nw_t(diff)), 2),
            win=round(float((diff > 0).mean()), 3),
            mean_abs_delta=round(float(delta.abs().mean()), 4),
            mean_turn=round(float(turn.mean()), 4),
            cost_drag=round(float(2 * COST_BPS / 1e4 * turn.mean() * 52), 4),
            yearly={str(k): round(float(v), 4) for k, v in yr['diff'].items()})
        print(f'== {tag} ({len(bt)}w) base {p_base} overlay {p_over} '
              f'diff {diff.mean()*1e4:+.2f}bps t={nw_t(diff):+.2f}')
        print(yr.round(4).to_string())

    # deployed §23 baseline: blend2 (two-vintage fusion, buffer long 100,
    # deferred short 10), 2020-2026.  Same overlay rule.
    blend2_path = ROOT / 'outputs/wf3y_2018/blend2_curve.csv'
    if blend2_path.exists():
        b2 = pd.read_csv(blend2_path, parse_dates=['date']).set_index('date')
        b2 = b2.rename(columns={'long_buf100': 'long_net_return',
                                'short_sf': 'short_net_return',
                                'bench': 'benchmark_net_return'})
        b2 = b2.loc[b2.index.isin(signal.index)]
        bt, delta, turn = backtest(b2, signal)
        diff = bt.overlay - bt.base
        yr = pd.DataFrame({'base': yearly(bt.base), 'overlay': yearly(bt.overlay)})
        yr['diff'] = yr.overlay - yr.base
        bt.to_csv(OUT / 'blend2_curve.csv', encoding='utf-8')
        yr.to_csv(OUT / 'blend2_yearly.csv', encoding='utf-8')
        summary['blend2'] = dict(
            weeks=int(len(bt)), decomposition=decompose(b2),
            base=metrics(bt.base), overlay=metrics(bt.overlay),
            diff_bps=round(float(diff.mean() * 1e4), 2),
            nw_t=round(float(nw_t(diff)), 2),
            win=round(float((diff > 0).mean()), 3),
            mean_abs_delta=round(float(delta.abs().mean()), 4),
            mean_turn=round(float(turn.mean()), 4),
            yearly={str(k): round(float(v), 4) for k, v in yr['diff'].items()})
        print(f'== blend2 ({len(bt)}w) base {summary["blend2"]["base"]} '
              f'overlay {summary["blend2"]["overlay"]} '
              f'diff {diff.mean()*1e4:+.2f}bps t={nw_t(diff):+.2f}')
        print(yr.round(4).to_string())

    # sensitivity: slope, cap, cost model
    sens = []
    for kappa in [5.0, 10.0, 20.0]:
        for dmax in [0.05, 0.10, 0.15, 0.20]:
            for cost in [0.0, 3.0, 10.0]:
                row = dict(kappa=kappa, delta_max=dmax, cost_bps=cost)
                for tag, curve in curves.items():
                    bt, _, _ = backtest(curve, signal, kappa=kappa, dmax=dmax, cost_bps=cost)
                    diff = bt.overlay - bt.base
                    row[f'{tag}_bps'] = round(float(diff.mean() * 1e4), 2)
                    row[f'{tag}_t'] = round(float(nw_t(diff)), 2)
                sens.append(row)
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / 'sensitivity.csv', index=False, encoding='utf-8')

    # diagnostic: 40-week trend rule (the best-looking simple rule), same band
    mi = df.market_ret1
    raw = mi.rolling(40).sum() / mi.rolling(40).std()
    z = ((raw - raw.rolling(52, min_periods=26).mean()) /
         raw.rolling(52, min_periods=26).std()).clip(-2, 2)
    trend = pd.DataFrame({'forecast': np.tanh(z)}, index=df.index).dropna()
    trend_out = {}
    for tag, curve in curves.items():
        bt, delta, turn = backtest(curve, trend, kappa=1.0, dmax=DELTA_MAX,
                                   cost_bps=COST_BPS)
        diff = bt.overlay - bt.base
        yr = pd.DataFrame({'base': yearly(bt.base), 'overlay': yearly(bt.overlay)})
        yr['diff'] = yr.overlay - yr.base
        yr.to_csv(OUT / f'trend_yearly_{tag}.csv', encoding='utf-8')
        trend_out[tag] = dict(diff_bps=round(float(diff.mean() * 1e4), 2),
                              nw_t=round(float(nw_t(diff)), 2),
                              mean_abs_delta=round(float(delta.abs().mean()), 4),
                              yearly={str(k): round(float(v), 4)
                                      for k, v in yr['diff'].items()})
    summary['trend_diagnostic'] = trend_out

    # break-even timing correlation: weekly timing P&L coefficient vs cost
    be = {}
    for tag, curve in curves.items():
        bt, delta, turn = backtest(curve, signal)
        dec_ = dec[tag]
        sm = float(curve.benchmark_net_return.std(ddof=1))
        smu = float(signal.reindex(curve.index).forecast.std(ddof=1))
        gain_per_rho = KAPPA * dec_['beta'] * smu * sm
        cost = 2 * COST_BPS / 1e4 * float(turn.mean())
        be[tag] = dict(gain_bps_per_rho=round(gain_per_rho * 1e4, 3),
                       cost_bps_wk=round(cost * 1e4, 3),
                       breakeven_ic=round(cost / gain_per_rho, 4))
    summary['breakeven'] = be

    # oracle ceiling: perfect forecast of the market anomaly, same band
    oracle = {}
    for tag, curve in curves.items():
        m = curve.benchmark_net_return
        sig = pd.DataFrame({'forecast': (m - m.mean())}, index=curve.index)
        bt, _, _ = backtest(curve, sig, cost_bps=COST_BPS)
        oracle[tag] = metrics(bt.overlay)
    summary['oracle'] = oracle
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                      encoding='utf-8')
    signal.to_csv(OUT / 'signal.csv', encoding='utf-8')
    print('\nwrote', OUT)
    print('forecast IC', ic)
    print('oracle', oracle)


if __name__ == '__main__':
    main()
