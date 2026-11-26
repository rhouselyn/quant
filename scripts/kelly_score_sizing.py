"""Per-stock Kelly sizing from calibrated scores (mu_theta position control).

Follow-up to kelly_topk_blend.py.  Three facts established there / here:
(1) blending portfolio weights across the nested top-k books is ALWAYS a
    monotone rank-decay weighting; uniform pi over k gives the harmonic decay
    omega(j) = (H_20 - H_{j-1})/20: 18.0% / 3.8% / 0.25% for ranks 1 / 10 / 20
    -- "equal votes over k" is NOT fair to stocks.
(2) blending SCORES across k adds no information: the 20 books are truncations
    of ONE ranking, so any blend is a monotone transform of s_i and the
    ordering (the only thing a score carries cross-sectionally) is unchanged.
    Legitimate score fusion is across models/seeds (deployed 3-seed z-mean).
(3) what CAN differentiate stocks beyond rank: use score MAGNITUDE.  mu_theta:
    trailing OLS r ~ a + b*s on the pooled top-M by score -> expected weekly
    return per name; Sigma: single-factor rho*sig2*11' + (1-rho)*sig2*I from
    trailing per-stock returns; then the per-stock Kelly QP
        max mu'w - (gamma/2) w'Sigma w   s.t.  w >= 0, sum w <= 1 (cash ok)
    optionally w_i <= cap and/or forced full investment.  Weights respond to
    score GAPS (dispersion-driven concentration), not to membership votes.

Webpage reference: user cites "Top-10 / Top-20 (direct vs Kelly)" with a
mu_theta recipe; the page is not available here, so mu is implemented in the
standard way above.  Variants mirror that contrast: pool P in {10, 20},
direct EW top-P vs Kelly-sized, gamma grid, cap / no-cash ablations.

Same accounting as the repo: drifted weights, 10bps on buys+sells, close-to-
close proxy, missing returns flat.  Cash earns 0 and is never traded.
Estimation windows run on the global val+test timeline (strictly past), so
test weeks need no burn-in; validation keeps the last 24 weeks.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, SPLITS, perf  # noqa: E402
from longonly_topn_ensemble import fused_frame  # noqa: E402

OUT = Path('outputs/kelly_score_sizing')
H = 52            # trailing weeks for calibration and variance
M = 100           # calibration pool: top-M by score each week
POOLS = [10, 20]  # candidate book pools (webpage's Top-10 / Top-20)
GAMMAS = [1, 2, 4, 8]


def load_fused():
    frames, by_date = {}, {}
    for split, fname in SPLITS.items():
        p = fused_frame(fname)
        p['split'] = split
        frames[split] = p
        for d, g in p.groupby('date'):
            by_date[d] = g.sort_values('rank')
    return frames, by_date, sorted(by_date)


def estimate_cache(by_date, dates):
    """For every date with >= H weeks of history: (a, b, s2, rho) from the
    strictly-past window (global timeline, so test weeks inherit validation
    history)."""
    est = {}
    for i, d in enumerate(dates):
        if i < H:
            continue
        hist_frames = [by_date[x].head(M)[['score', 'r']] for x in dates[i - H:i]]
        hist = pd.concat(hist_frames)
        hist = hist[np.isfinite(hist.r)]
        piv = pd.DataFrame({x: by_date[x].head(M).set_index('symbol').r
                            for x in dates[i - H:i]}).T.dropna(axis=1, how='all')
        s2 = float(piv.var(ddof=1).mean())
        mvar = float(piv.mean(axis=1).var(ddof=1))
        n = piv.shape[1]
        rho = float(np.clip((mvar - s2 / n) / (s2 * (1 - 1 / n)), 0., 0.95)) if s2 > 0 else 0.
        if len(hist) < 100 or hist.score.std() < 1e-12:
            a, b = float(hist.r.mean() if len(hist) else 0.), 0.
        else:
            b, a = np.polyfit(hist.score.to_numpy(), hist.r.to_numpy(), 1)
        est[d] = (float(a), float(b), s2, rho)
    return est


def kelly_w(mu, gamma, s2, rho, cap=1.0, require_full=False):
    """max mu'w - (gamma/2) w'Sigma w, w>=0, sum w <= 1 (or = 1). SLSQP."""
    from scipy.optimize import minimize
    P = len(mu)
    S = rho * s2 * np.ones((P, P)) + (1 - rho) * s2 * np.eye(P)
    if require_full:
        cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1,
                 'jac': lambda w: np.ones(P)}]
    else:
        cons = [{'type': 'ineq', 'fun': lambda w: 1 - w.sum(),
                 'jac': lambda w: -np.ones(P)}]
    res = minimize(lambda w: -(mu @ w - gamma / 2 * w @ S @ w),
                   np.full(P, 1. / P),
                   jac=lambda w: -(mu - gamma * (S @ w)),
                   bounds=[(0., cap)] * P, constraints=cons,
                   method='SLSQP', options=dict(maxiter=300, ftol=1e-12))
    w = np.clip(res.x, 0., cap)
    return w / w.sum() if require_full else w


def step(prev, target, rets, cost_bps=COST):
    keys = set(target) | set(prev)
    to = sum(max(target.get(s, 0.) - prev.get(s, 0.), 0.) for s in keys)
    to += sum(max(prev.get(s, 0.) - target.get(s, 0.), 0.) for s in keys)
    gross = sum(w * rets.get(s, 0.) for s, w in target.items())
    net = (1 - to * cost_bps / 1e4) * (1 + gross) - 1
    drift = {s: w * (1 + rets.get(s, 0.)) / (1 + gross) for s, w in target.items()}
    return gross, net, to, drift


def sized_book(by_date, eval_dates, est, pool, mode, gamma=None, cap=1.0,
               require_full=False):
    """mode 'direct' = EW top-pool; 'kelly' = calibrated per-stock Kelly."""
    prev, rows = {}, []
    for d in eval_dates:
        g = by_date[d]
        names = g.symbol.tolist()[:pool]
        rets = dict(zip(g.symbol, g.r.fillna(0.)))
        if mode == 'direct':
            w = np.full(pool, 1. / pool)
        else:
            if d not in est:
                continue
            a, b, s2, rho = est[d]
            mu = a + b * g.score.to_numpy()[:pool]
            w = kelly_w(mu, gamma, s2, rho, cap, require_full)
        target = {s: float(x) for s, x in zip(names, w)}
        gross, net, to, prev = step(prev, target, rets)
        W = float(w.sum())
        winv = w / W if W > 0 else w
        rows.append(dict(date=d, net=net, excess=net - float(g.r.mean()), to=to,
                         invest=W, cash=1 - W,
                         active=int((w > 0.01).sum()),
                         eff_n=1. / np.sum(winv ** 2) if W > 0 else 0.,
                         sdisp=float(g.score.to_numpy()[:pool].std())))
    return pd.DataFrame(rows).set_index('date')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    frames, by_date, dates = load_fused()
    est = estimate_cache(by_date, dates)
    val_dates = [d for d in dates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in dates if by_date[d].split.iloc[0] == 'test']
    print(f'{len(val_dates)} val weeks, {len(test_dates)} test weeks; '
          f'{len(est)} dates with >= {H}-week history')

    cand = {}
    for P in POOLS:
        cand[f'direct{P}'] = dict(pool=P, mode='direct')
        for g in GAMMAS:
            cand[f'k{P}_g{g}'] = dict(pool=P, mode='kelly', gamma=g)
        cand[f'k{P}_g1_cap15'] = dict(pool=P, mode='kelly', gamma=1, cap=0.15)
        cand[f'k{P}_g2_full'] = dict(pool=P, mode='kelly', gamma=2, require_full=True)

    def sharpe(x):
        x = x.dropna()
        return x.mean() / x.std(ddof=1) * np.sqrt(52) if len(x) > 4 else np.nan

    books, rows = {}, []
    kwin = None      # common kelly validation window (post burn-in)
    for key, spec in cand.items():
        bv = sized_book(by_date, val_dates, est, **spec)
        bt = sized_book(by_date, test_dates, est, **spec)
        books[key] = (bv, bt)
        if spec['mode'] == 'kelly' and kwin is None:
            kwin = bv.index
    for key, spec in cand.items():
        bv, bt = books[key]
        q = perf(bt)
        rows.append(dict(key=key, val_weeks=len(bv),
                         val_sharpe=sharpe(bv.net) if spec['mode'] == 'kelly'
                         else sharpe(bv.net.reindex(kwin)),
                         test_weeks=len(bt), test_sharpe=q['sharpe'],
                         test_ann=q['annual'], test_maxdd=q['maxdd'],
                         test_excess_bps=q['excess_bps'], test_t=q['t'],
                         turnover=q['turnover'],
                         invest=bt.invest.mean(), cash_wks=float((bt.cash > 0.5).mean()),
                         active=bt.active.mean(), eff_n=bt.eff_n.mean()))
    tab = pd.DataFrame(rows).sort_values('val_sharpe', ascending=False)
    tab.to_csv(OUT / 'variants.csv', index=False)
    cols = ['key', 'val_weeks', 'val_sharpe', 'test_weeks', 'test_sharpe', 'test_ann',
            'test_maxdd', 'test_excess_bps', 'test_t', 'turnover', 'invest',
            'cash_wks', 'active', 'eff_n']
    print(f'\ncommon kelly validation window: {len(kwin)} weeks '
          f'({kwin[0].date()} -> {kwin[-1].date()})')
    print('\n=== variants (sorted by validation Sharpe on that window) ===')
    print(tab[cols].round(3).to_string(index=False))

    print('\n=== test readout, paired weekly vs direct EW top-20 ===')
    base = books['direct20'][1].net
    for key in tab.key:
        bv = books[key][1]
        d = (bv.net - base).dropna()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 4 else np.nan
        q = perf(bv)
        print(f"{key:14s} sharpe={q['sharpe']:5.2f} ann={q['annual']:7.1%} "
              f"maxdd={q['maxdd']:7.1%} invest={bv.invest.mean():4.2f} "
              f"active={bv.active.mean():4.1f} effN={bv.eff_n.mean():5.1f} | "
              f"vs direct20: {1e4 * d.mean():+6.1f}bps/wk t={t:5.2f}")

    print('\n=== concentration vs week-start information (test) ===')
    for key in [str(tab.iloc[0].key), 'k20_g2', 'k20_g8']:
        b = books[key][1]
        if len(b) < 10 or cand[key]['mode'] != 'kelly':
            continue
        c1 = b.eff_n.corr(b.sdisp, method='spearman')
        c2 = b.active.corr(b.sdisp, method='spearman')
        print(f'{key:14s} spearman(effN, top-pool score std)={c1:+.2f}, '
              f'spearman(active, score std)={c2:+.2f}, '
              f'active range {b.active.min():.0f}..{b.active.max():.0f}')

    # One mid-test week of the validation winner: scores vs Kelly weights.
    wk = str(tab.iloc[0].key)
    if cand[wk]['mode'] == 'kelly':
        dm = test_dates[len(test_dates) // 2]
        g = by_date[dm]
        a, b, s2, rho = est[dm]
        pool = cand[wk]['pool']
        mu = a + b * g.score.to_numpy()[:pool]
        w = kelly_w(mu, cand[wk]['gamma'], s2, rho,
                    cand[wk].get('cap', 1.0), cand[wk].get('require_full', False))
        print(f'\n=== {wk}: one week ({dm.date()}), score -> mu -> weight ===')
        print('b=%.4f rho=%.2f sigma=%.3f' % (b, rho, np.sqrt(s2)))
        for j in range(pool):
            print(f'rank {j+1:2d}  s={g.score.to_numpy()[j]:+5.2f}  '
                  f'mu={1e4*mu[j]:+6.1f}bps  w={w[j]:5.1%}')

    books[wk][1].to_csv(OUT / 'winner_test_weekly.csv')
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
