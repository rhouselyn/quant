"""Dynamic Top-K breadth sizing with a position-management (mean-variance) rule.

Question: instead of a fixed N, can a weekly-chosen k_t beat N=20, where k_t is
picked like a position size -- maximise  U(k) = E[ret(k)] - (theta/2)*Var(k) - cost(k),
with all inputs estimated from a trailing window (no lookahead)?

Estimates per week t (trailing H weeks of score+realised pairs):
- alpha-by-rank curve a(i): isotonic-decreasing bucket means of realised returns
  by score rank (width 5, ranks 1..200).
- single-factor variance: s2 = mean per-stock weekly variance, rho = EW-universe
  variance / s2  ->  Var(EW top-k) = rho*s2 + (1-rho)*s2/k.
- cost(k) = turnover from current (drifted) book to the EW top-k book, 10 bps
  per unit buys+sells notional, same accounting as engine long_only_backtest.

theta is selected on validation net Sharpe and read on test. Baselines: fixed-N
grid (same accounting) and a per-week ex-post oracle (upper bound).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COST = 10.0                      # bps per unit buys+sells notional
H = 26                           # trailing weeks for all estimates
GRID = list(range(5, 151, 5))    # candidate k
THETAS = [0., 2., 5., 10., 20., 40., 80.]
RUN = 'real_hierarchical_580_h5_15ep_lambda1'
OUT = Path('outputs/dynamic_topk_sizing')


def load(run):
    frames = []
    for split, fname in (('validation', 'validation_predictions.parquet'),
                         ('test', 'predictions.parquet')):
        p = pd.read_parquet(Path('outputs') / run / fname)
        p['date'] = pd.to_datetime(p['date'])
        p = p.dropna(subset=['score']).copy()
        p['split'] = split
        frames.append(p)
    p = pd.concat(frames, ignore_index=True).sort_values('date')
    p['r'] = np.expm1(p.realized_return)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    return p


def pava_decreasing(y, w):
    """Weighted isotonic regression, non-increasing. Returns fitted values."""
    y, w = list(y), list(w)
    lvl, wt, cnt = [], [], []
    for yi, wi in zip(y, w):
        lvl.append(yi); wt.append(wi); cnt.append(1)
        while len(lvl) > 1 and lvl[-2] < lvl[-1]:
            m = (lvl[-2] * wt[-2] + lvl[-1] * wt[-1]) / (wt[-2] + wt[-1])
            lvl[-2:] = [m]; wt[-2:] = [wt[-2] + wt[-1]]; cnt[-2:] = [cnt[-2] + cnt[-1]]
    return np.repeat(lvl, cnt)


def estimate(hist, max_rank=200, bw=5):
    """Alpha-by-rank curve + variance parameters from a trailing window."""
    nb = max_rank // bw
    valid = hist[np.isfinite(hist.r)]
    grp = valid.groupby(np.ceil(valid['rank'] / bw).clip(1, nb).astype(int)).r
    means = grp.mean().reindex(range(1, nb + 1))
    cnts = grp.count().reindex(range(1, nb + 1)).fillna(0)
    uni = valid.r.mean()
    means = means.fillna(uni)
    cnts = cnts + 1.0                     # pull empty/thin buckets toward universe mean
    means = means.where(cnts > 5, (means * cnts + uni * 5) / (cnts + 5))
    alpha_b = pava_decreasing(means.to_numpy(), cnts.to_numpy())
    alpha_i = np.repeat(alpha_b, bw)      # per-rank curve, index 0 -> rank 1
    piv = valid.pivot_table(index='date', columns='symbol', values='r')
    s2 = float(piv.var(ddof=1).mean())
    mvar = float(piv.mean(axis=1).var(ddof=1))
    n = piv.shape[1]
    rho = float(np.clip((mvar - s2 / n) / (s2 * (1 - 1 / n)), 0., 0.95)) if s2 > 0 else 0.
    return alpha_i, s2, rho


def step(prev, target, rets, cost_bps=COST):
    """Engine accounting: cost on buys+sells notional, drifted weights."""
    keys = set(target) | set(prev)
    to = sum(max(target.get(s, 0.) - prev.get(s, 0.), 0.) for s in keys)
    to += sum(max(prev.get(s, 0.) - target.get(s, 0.), 0.) for s in keys)
    gross = sum(w * rets.get(s, 0.) for s, w in target.items())
    net = (1 - to * cost_bps / 1e4) * (1 + gross) - 1
    drift = {s: w * (1 + rets.get(s, 0.)) / (1 + gross) for s, w in target.items()}
    return gross, net, to, drift


def score_map_alpha(hist, g):
    """Position-sizing analog: map THIS week's scores to expected returns via a
    trailing OLS calibration r ~ a + b*score. Returns per-rank expected alpha for
    the current ranking (b unclipped: b<0 flattens/widens the book endogenously)."""
    v = hist[np.isfinite(hist.r)]
    if len(v) < 100 or v.score.std() < 1e-12:
        return np.repeat(v.r.mean() if len(v) else 0., 200)
    b, a = np.polyfit(v.score, v.r, 1)
    return a + b * g.score.to_numpy()[:200]


def run_dynamic(by_date, dates, theta, eval_split, alpha_var_cache):
    prev, rows = {}, []
    for d in dates:
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        alpha_i, s2, rho = alpha_var_cache[d]
        cum = np.cumsum(alpha_i)
        best_u, best_k = -np.inf, None
        keys_prev = set(prev)
        for k in GRID:
            mu = cum[k - 1] / k
            var = rho * s2 + (1 - rho) * s2 / k
            tgt = {s: 1 / k for s in names[:k]}
            keys = set(tgt) | keys_prev
            to = sum(max(tgt.get(s, 0.) - prev.get(s, 0.), 0.) for s in keys)
            to += sum(max(prev.get(s, 0.) - tgt.get(s, 0.), 0.) for s in keys)
            u = mu - (theta / 2) * var - to * COST / 1e4
            if u > best_u:
                best_u, best_k = u, k
        if best_k is None:
            raise RuntimeError(f'no k chosen at {d}: mu_nan={np.isnan(cum).any()} '
                               f's2={s2} rho={rho} prev_nan={sum(not np.isfinite(w) for w in prev.values())}')
        target = {s: 1 / best_k for s in names[:best_k]}
        gross, net, to, prev = step(prev, target, rets)
        rows.append(dict(date=d, k=best_k, net=net, turnover=to, split=eval_split))
    return pd.DataFrame(rows).set_index('date')


def run_fixed(by_date, dates, n):
    prev, rows = {}, []
    for d in dates:
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        target = {s: 1 / n for s in names[:n]}
        gross, net, to, prev = step(prev, target, rets)
        rows.append(dict(date=d, net=net, turnover=to))
    return pd.DataFrame(rows).set_index('date')


def perf(x):
    x = x.dropna()
    if not len(x):
        return dict(sharpe=0., ann=0., maxdd=0., mean_bps=0.)
    eq = (1 + x).cumprod()
    return dict(sharpe=x.mean() / x.std(ddof=1) * np.sqrt(52), ann=(1 + x.mean()) ** 52 - 1,
                maxdd=(eq / eq.cummax() - 1).min(), mean_bps=1e4 * x.mean())


def diagnose_opt_k(p, by_date, dates, cache):
    """Is the ex-post best k predictable from information known at week start?

    k_opt = argmax_k mean realised return of the Top-k (no cost, upper bound).
    Features (all known at t): score dispersion, top20-vs-21..40 score gap,
    trailing 8w rank IC, trailing 26w universe vol, trailing average correlation.
    Reported as Spearman rank correlation with k_opt over all eval weeks.
    """
    rows = []
    for i, d in enumerate(dates):
        g = by_date[d]
        r = g.r.to_numpy()
        if not np.isfinite(r[:150]).any():
            continue
        k_opt = GRID[int(np.argmax([np.nanmean(r[:k]) if np.isfinite(r[:k]).any() else -np.inf
                                    for k in GRID]))]
        hist = p[p.date.isin(dates[max(0, i - H):i])]
        _, _, rho = cache[d]
        ic8 = p[(p.date.isin(dates[max(0, i - 8):i]))].groupby('date').rank_ic.mean().mean()
        ew = hist.groupby('date').r.mean()
        rows.append(dict(date=d, k_opt=k_opt, score_disp=g.score.std(),
                         gap20_40=g.score.to_numpy()[:20].mean() - g.score.to_numpy()[20:40].mean(),
                         ic8=ic8, uni_vol=ew.std(ddof=1), rho=rho))
    f = pd.DataFrame(rows).set_index('date')
    out = {c: f.k_opt.corr(f[c], method='spearman') for c in
           ('score_disp', 'gap20_40', 'ic8', 'uni_vol', 'rho')}
    print('\n=== ex-post optimal k vs week-start features (Spearman, all eval weeks) ===')
    print(f"k_opt mean={f.k_opt.mean():.0f} median={f.k_opt.median():.0f} "
          f"min={f.k_opt.min():.0f} max={f.k_opt.max():.0f} weeks={len(f)}")
    print(pd.Series(out).round(3).to_string())
    return f


def main():
    pd.set_option('display.width', 250)
    OUT.mkdir(parents=True, exist_ok=True)
    p = load(RUN)
    by_date = {d: g.sort_values('rank') for d, g in p.groupby('date')}
    dates = sorted(by_date)

    # Trailing-window estimates for every date (strictly past data only).
    # cache_rank: alpha from trailing rank buckets; cache_score: this week's
    # scores mapped through a trailing score->return calibration.
    alpha_var_cache, score_cache = {}, {}
    for i, d in enumerate(dates):
        hist = p[p.date.isin(dates[i - H:i])] if i >= H else p.iloc[:0]
        if i >= H:
            alpha_var_cache[d] = estimate(hist)
            _, s2, rho = alpha_var_cache[d]
            score_cache[d] = (score_map_alpha(hist, by_date[d]), s2, rho)
        else:
            alpha_var_cache[d] = score_cache[d] = None
    eval_dates = [d for d in dates if alpha_var_cache[d] is not None]
    val_dates = [d for d in eval_dates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in eval_dates if by_date[d].split.iloc[0] == 'test']

    # Fixed-N grid.
    fixed = {}
    print('=== fixed N (engine accounting, 10bps) ===')
    rows = []
    for n in GRID:
        bv = run_fixed(by_date, val_dates, n)
        bt = run_fixed(by_date, test_dates, n)
        fixed[n] = (bv, bt)
        pv, pt = perf(bv.net), perf(bt.net)
        rows.append(dict(N=n, val_sharpe=pv['sharpe'], test_sharpe=pt['sharpe'],
                         test_ann=pt['ann'], test_maxdd=pt['maxdd'],
                         test_bps=pt['mean_bps'], turnover=bt.turnover.mean()))
    tab_n = pd.DataFrame(rows)
    print(tab_n.round(3).to_string(index=False))
    best_fixed = int(tab_n.sort_values('val_sharpe').iloc[-1].N)

    # Dynamic-k per theta, two alpha variants.
    print('\n=== dynamic k: U(k) = mu_k - (theta/2)*Var_k - cost ===')
    tabs, dyns = {}, {}
    for variant, cache in (('rank-curve', alpha_var_cache), ('score-map', score_cache)):
        rows, dyn = [], {}
        for th in THETAS:
            bv = run_dynamic(by_date, val_dates, th, 'validation', cache)
            bt = run_dynamic(by_date, test_dates, th, 'test', cache)
            dyn[th] = (bv, bt)
            pv, pt = perf(bv.net), perf(bt.net)
            rows.append(dict(variant=variant, theta=th, val_sharpe=pv['sharpe'],
                             test_sharpe=pt['sharpe'], test_ann=pt['ann'],
                             test_maxdd=pt['maxdd'], test_bps=pt['mean_bps'],
                             k_mean=bt.k.mean(), k_min=bt.k.min(), k_max=bt.k.max(),
                             turnover=bt.turnover.mean()))
        tabs[variant] = pd.DataFrame(rows)
        dyns[variant] = dyn
        print(f'--- {variant} ---')
        print(tabs[variant].drop(columns='variant').round(3).to_string(index=False))
    tab_t = pd.concat(tabs, ignore_index=True)
    best_variant = tab_t.sort_values('val_sharpe').iloc[-1]
    best_th = float(best_variant.theta)
    best_vname = str(best_variant.variant)

    # Oracle: ex-post best k each week (path-aware), an upper bound.
    prev, orc = {}, []
    for d in test_dates:
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        cands = []
        for k in GRID:
            target = {s: 1 / k for s in names[:k]}
            cands.append((k, step(prev, target, rets)))
        k, (gross, net, to, _) = max(cands, key=lambda c: c[1][1])
        _, _, _, prev = step(prev, {s: 1 / k for s in names[:k]}, rets)
        orc.append(dict(date=d, k=k, net=net))
    orc = pd.DataFrame(orc).set_index('date')

    diagnose_opt_k(p, by_date, eval_dates, alpha_var_cache)

    # Head-to-head on test.
    print(f'\n=== test readout ({best_vname} theta*={best_th}, fixed N* on validation = {best_fixed}) ===')
    bt_dyn = dyns[best_vname][best_th][1]
    _, bt_fix = fixed[best_fixed]
    _, bt_20 = fixed[20]
    for label, b in (('dynamic', bt_dyn), (f'fixed N*={best_fixed}', bt_fix),
                     ('fixed N=20', bt_20), ('oracle', orc)):
        q = perf(b.net)
        print(f"{label:16s} sharpe={q['sharpe']:6.2f} ann={q['ann']:7.1%} "
              f"maxdd={q['maxdd']:7.1%} bps/wk={q['mean_bps']:7.1f}")
    d = (bt_dyn.net - bt_20.net).dropna()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    print(f'dynamic vs N=20: {1e4 * d.mean():+.1f} bps/wk, paired t={t:.2f}, weeks={len(d)}')
    print(f'dynamic k path (test): mean={bt_dyn.k.mean():.0f} '
          f'median={bt_dyn.k.median():.0f} changes/wk={bt_dyn.k.diff().abs().mean():.1f}')

    tab_n.to_csv(OUT / 'fixed_n_grid.csv', index=False)
    tab_t.to_csv(OUT / 'theta_grid.csv', index=False)
    bt_dyn.to_csv(OUT / 'dynamic_test_weekly.csv')
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
