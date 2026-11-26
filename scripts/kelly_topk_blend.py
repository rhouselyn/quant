"""Kelly-style position sizing across Top-K breadth: blend the nested EW
top-k books (k=1..20) with weights pi chosen by a constrained Kelly QP.

Question (user proposal): give every k in 1..20 a "position" pi_k (Kelly-like),
weight stocks inside each top-k equally, then blend -- final stock weight
omega(rank j) = sum_{k>=j} pi_k / k.  Fact used throughout: any such blend is
exactly a monotone non-increasing rank weighting (pi_k = k*(omega_k -
omega_{k+1}), omega_21 = 0), so the whole family is "rank-decay weighting" and
Kelly is one principled way to pick the decay shape.

Estimators (trailing data only):
- mu_k: mean weekly gross return of the top-k book, isotonic-decreasing in k.
- Sigma: single-factor analytic form for nested EW books,
  Cov(r_j, r_k) = a + b/max(j,k), a = rho*sig2 (common factor),
  b = (1-rho)*sig2 (idio), fitted from Var(r_k) ~ a + b/k, rho capped 0.95.
  Variant 'sample': covariance shrunk 50% toward the factor form.
- pi = argmax mu'pi - (gamma/2) pi'Sigma pi on the simplex (SLSQP).
  gamma=1 is full (Gaussian log-optimal) Kelly; gamma>1 fractional/conservative.
  'naive' baseline: per-k independent Kelly ratio mu_k/Var_k normalised --
  the literal reading of the proposal; ignores the overlap between books.

Variants: static pi fitted on the full validation window (repo selection
convention; test readout is out-of-sample) and rolling pi re-fitted weekly from
a trailing H-week window (strictly past; history carries across the split
boundary so the test readout needs no burn-in).

Baselines under identical engine accounting: fixed N=1..20, uniform pi (equal
vote over k), power-decay rank weights omega_j ~ j^-alpha.  Select on
validation net Sharpe, read on test, paired-test vs fixed N=20.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import COST, SPLITS, perf  # noqa: E402
from longonly_topn_ensemble import fused_frame  # noqa: E402
from dynamic_topk_sizing import pava_decreasing  # noqa: E402

OUT = Path('outputs/kelly_topk_blend')
KMAX = 20
KS = np.arange(1, KMAX + 1)
ALPHAS = [0.25, 0.5, 1.0, 1.5, 2.0]
GAMMAS = [1, 2, 4, 8]
HS = [52, 104]


# ---------------------------------------------------------------- data


def load_fused():
    """Fused 3-seed frame for both splits, ranked per date; R = gross weekly
    returns of the nested EW top-k books (missing returns flat, engine-like)."""
    frames, by_date = {}, {}
    for split, fname in SPLITS.items():
        p = fused_frame(fname)
        p['split'] = split
        frames[split] = p
        for d, g in p.groupby('date'):
            by_date[d] = g.sort_values('rank')
    dates = sorted(by_date)
    rows = {}
    for d in dates:
        r = by_date[d].r.fillna(0.).to_numpy()
        if len(r) >= KMAX:
            rows[d] = np.cumsum(r[:KMAX]) / KS
    R = pd.DataFrame.from_dict(rows, orient='index')
    R.index.name = 'date'
    R.columns = KS
    return frames, by_date, dates, R


# ---------------------------------------------------------------- kelly machinery


def factor_sigma(R):
    """Analytic nested-book covariance from Var(r_k) ~ a + b/k, rho<=0.95."""
    v = R.var(ddof=1).to_numpy()
    b, a = np.polyfit(1. / KS, v, 1)
    a, b = max(a, 0.), max(b, 1e-12)
    rho = a / (a + b)
    if rho > 0.95:                       # cap common-factor share
        b = a * (0.05 / 0.95)
    S = a + b / np.maximum.outer(KS, KS)
    return (S + S.T) / 2


def kelly_pi(R, gamma, cov='factor'):
    """argmax mu'pi - (gamma/2) pi'Sigma pi over the simplex, SLSQP."""
    mu = pava_decreasing(R.mean().to_numpy(), np.ones(KMAX))
    if cov == 'factor':
        S = factor_sigma(R)
    else:
        S = 0.5 * R.cov().to_numpy() + 0.5 * factor_sigma(R)
        S = (S + S.T) / 2
    S = S + 1e-10 * np.eye(KMAX)
    from scipy.optimize import minimize
    res = minimize(lambda p: -(mu @ p - gamma / 2 * p @ S @ p),
                   np.full(KMAX, 1. / KMAX),
                   jac=lambda p: -(mu - gamma * (S @ p)),
                   bounds=[(0., 1.)] * KMAX,
                   constraints=[{'type': 'eq', 'fun': lambda p: p.sum() - 1,
                                 'jac': lambda p: np.ones(KMAX)}],
                   method='SLSQP', options=dict(maxiter=300, ftol=1e-12))
    pi = np.clip(res.x, 0., None)
    return pi / pi.sum()


def naive_pi(R):
    """Literal per-k Kelly ratio mu_k/Var_k, normalised; ignores overlap."""
    mu = pava_decreasing(R.mean().to_numpy(), np.ones(KMAX))
    v = R.var(ddof=1).to_numpy()
    f = np.clip(mu / np.maximum(v, 1e-12), 0., None)
    return f / f.sum()


def kernel_pi(alpha):
    """pi inducing omega_j ~ j^-alpha (a monotone rank weighting)."""
    omega = KS ** (-alpha)
    omega = omega / omega.sum()
    omega1 = np.append(omega, 0.)
    return KS * (omega1[:-1] - omega1[1:])


def implied_omega(pi):
    """Stock weight by rank: omega_j = sum_{k>=j} pi_k / k (reverse cumsum)."""
    return np.cumsum((pi / KS)[::-1])[::-1]


# ---------------------------------------------------------------- accounting


def step(prev, target, rets, cost_bps=COST):
    keys = set(target) | set(prev)
    to = sum(max(target.get(s, 0.) - prev.get(s, 0.), 0.) for s in keys)
    to += sum(max(prev.get(s, 0.) - target.get(s, 0.), 0.) for s in keys)
    gross = sum(w * rets.get(s, 0.) for s, w in target.items())
    net = (1 - to * cost_bps / 1e4) * (1 + gross) - 1
    drift = {s: w * (1 + rets.get(s, 0.)) / (1 + gross) for s, w in target.items()}
    return gross, net, to, drift


def blended_book(by_date, dates, pi_fn, label):
    """Engine accounting over the blended book; pi_fn(d)->pi or None to skip."""
    prev, rows = {}, []
    cols = ['date', 'net', 'excess', 'to', 'eff_n', 'pi1_5', 'pi16_20', 'strategy']
    for d in dates:
        pi = pi_fn(d)
        if pi is None:
            continue
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        omega = implied_omega(pi)
        target = {s: float(w) for s, w in zip(names[:KMAX], omega)}
        gross, net, to, prev = step(prev, target, rets)
        rows.append(dict(date=d, net=net, excess=net - float(g.r.mean()),
                         to=to, eff_n=1. / np.sum(omega ** 2),
                         pi1_5=float(pi[:5].sum()), pi16_20=float(pi[15:].sum()),
                         strategy=label))
    return pd.DataFrame(rows, columns=cols).set_index('date')


def perf_safe(b):
    if not len(b) or b.net.dropna().empty:
        nan = dict(weeks=0, sharpe=np.nan, annual=np.nan, maxdd=np.nan,
                   excess_bps=np.nan, t=np.nan, turnover=np.nan, mean_bps=np.nan,
                   cum=np.nan)
        return nan
    return perf(b)


def static_fn(pi):
    return lambda d: pi


def rolling_fn(R, H, gamma, cov):
    def pi_fn(d):
        hist = R[R.index < d].tail(H)
        return kelly_pi(hist, gamma, cov) if len(hist) >= H else None
    return pi_fn


# ---------------------------------------------------------------- main


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    frames, by_date, dates, R = load_fused()
    val_dates = [d for d in dates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in dates if by_date[d].split.iloc[0] == 'test']
    R_val = R[R.index.isin(val_dates)]
    print(f'{len(val_dates)} val weeks, {len(test_dates)} test weeks, '
          f'R shape {R.shape}')

    # Candidate registry. Fixed N and kernels run through the SAME blended
    # engine (pi = e_k / kernel pi) so every number below is apples-to-apples.
    cand = {}
    for n in KS:
        pi = np.zeros(KMAX); pi[n - 1] = 1.
        cand[f'fixed{n}'] = (f'fixed N={n}', static_fn(pi))
    cand['uniform'] = ('uniform pi (vote over k)', static_fn(np.full(KMAX, 1. / KMAX)))
    for a in ALPHAS:
        cand[f'pow{a}'] = (f'rank kernel j^-{a}', static_fn(kernel_pi(a)))
    cand['naive_kelly'] = ('per-k Kelly ratio mu/var (val fit)',
                           static_fn(naive_pi(R_val)))
    for g in GAMMAS:
        cand[f'static_g{g}'] = (f'static Kelly gamma={g} (val fit)',
                                static_fn(kelly_pi(R_val, g)))
    cand['static_g2_sc'] = ('static Kelly gamma=2, sample cov (val fit)',
                            static_fn(kelly_pi(R_val, 2, 'sample')))
    for H in HS:
        for g in ([1, 2, 4, 8] if H == 52 else [2]):
            cand[f'roll{H}_g{g}'] = (f'rolling Kelly H={H} gamma={g}',
                                     rolling_fn(R, H, g, 'factor'))

    rows, books = [], {}
    for key, (label, pi_fn) in cand.items():
        bv = blended_book(by_date, val_dates, pi_fn, key)
        bt = blended_book(by_date, test_dates, pi_fn, key)
        books[key] = (bv, bt)
        rows.append(dict(key=key, label=label, val_weeks=len(bv), test_weeks=len(bt)))
    tab = pd.DataFrame(rows)

    # Selection on a COMMON validation window: every candidate's Sharpe is
    # computed on the same weeks (the intersection of non-empty val books =
    # the 24 weeks after the longest rolling burn-in), so rolling candidates
    # are not favoured by a lucky short window.  Candidates with no val weeks
    # at all (H=104 > 76) are unselectable.
    common_val = sorted(set.intersection(*[set(bv.index) for bv, _ in books.values() if len(bv)]))
    print(f'\ncommon validation-selection window: {len(common_val)} weeks '
          f'({common_val[0].date()} -> {common_val[-1].date()})')
    def sel_sharpe(bv):
        x = bv.net.reindex(common_val).dropna()
        return x.mean() / x.std(ddof=1) * np.sqrt(52) if len(x) > 4 else np.nan
    def full_perf(bt, col):
        q = perf_safe(bt)
        return q[col]
    tab['val_sharpe_sel'] = [sel_sharpe(books[k][0]) for k in tab.key]
    for col, src in [('val_sharpe_full', None), ('test_sharpe', 'sharpe'),
                     ('test_ann', 'annual'), ('test_maxdd', 'maxdd'),
                     ('test_excess_bps', 'excess_bps'), ('test_t', 't'),
                     ('turnover', 'turnover')]:
        tab[col] = [perf_safe(books[k][0])['sharpe'] if col == 'val_sharpe_full'
                    else full_perf(books[k][1], src) for k in tab.key]
    tab['eff_n'] = [books[k][1].eff_n.mean() for k in tab.key]
    tab = tab.sort_values('val_sharpe_sel', ascending=False)
    tab.to_csv(OUT / 'candidates.csv', index=False)
    cols = ['key', 'val_weeks', 'val_sharpe_sel', 'val_sharpe_full', 'test_weeks',
            'test_sharpe', 'test_ann', 'test_maxdd', 'test_excess_bps', 'test_t',
            'turnover', 'eff_n']
    print('\n=== all candidates (sorted by common-window validation Sharpe) ===')
    print(tab[cols].round(3).to_string(index=False))

    best = tab.iloc[0]
    bk = str(best.key)
    best_fixed = int(tab[tab.key.str.startswith('fixed')]
                     .sort_values('val_sharpe_sel').iloc[-1].key.removeprefix('fixed'))
    print(f"\nwinner on validation: {best.label}  |  best fixed N*={best_fixed}")

    # Equivalence check: blend pi <-> monotone rank weights, both directions.
    pi0 = kernel_pi(1.0)
    om0 = implied_omega(pi0)
    mono = bool(np.all(np.diff(om0) <= 1e-12))
    recon = bool(np.allclose(pi0, -KS * np.diff(np.append(om0, 0.))))
    print('\n=== representation check ===')
    print(f'omega(j) monotone non-increasing in rank: {mono}; '
          f'pi_k = k*(omega_k - omega_(k+1)) reconstructs pi exactly: {recon}')

    # Head-to-head on test, paired weekly.
    print('\n=== test readout (paired weekly vs fixed N=20) ===')
    base = books['fixed20'][1].net
    for key in [bk, f'fixed{best_fixed}', 'uniform', 'naive_kelly',
                'static_g1', 'static_g2', 'pow0.5', 'pow1.0', 'roll52_g4', 'roll52_g8'] \
            if bk not in ('roll52_g4', 'roll52_g8') else \
            [bk, f'fixed{best_fixed}', 'uniform', 'static_g2', 'pow1.0']:
        bv = books[key][1]
        q = perf(bv)
        d = (bv.net - base).dropna()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        print(f"{key:12s} sharpe={q['sharpe']:5.2f} ann={q['annual']:7.1%} "
              f"maxdd={q['maxdd']:7.1%} excess={q['excess_bps']:6.1f}bps/wk "
              f"turn={q['turnover']:.2f} effN={bv.eff_n.mean():5.1f} | "
              f"vs N=20: {1e4 * d.mean():+6.1f}bps/wk t={t:5.2f}")

    # Family upper bound (gross): any blend return = sum pi_k r_k <= max_k r_k
    # pointwise, so the per-week hindsight corner is the ceiling for EVERY
    # member of this family, Kelly included.
    R_test = R[R.index.isin(test_dates)]
    orc = R_test.max(axis=1)
    k_arg = R_test.idxmax(axis=1)
    print('\n=== family ceiling (hindsight best k per week, gross, test) ===')
    print(f"oracle corner: {1e4 * orc.mean():6.1f} bps/wk vs top-20 gross "
          f"{1e4 * R_test[KMAX].mean():6.1f} -> headroom {1e4 * (orc.mean() - R_test[KMAX].mean()):5.1f} bps/wk")
    print(f"argmax k distribution: mean={k_arg.mean():.1f}, "
          f"median={k_arg.median():.0f}, P10={k_arg.quantile(.1):.0f}, P90={k_arg.quantile(.9):.0f}")

    # Winner diagnostics: where pi sits, stability.
    btest = books[bk][1]
    print('\n=== winner diagnostics (test) ===')
    print(f"mean pi mass on k<=5: {btest.pi1_5.mean():.2f}, k>=16: {btest.pi16_20.mean():.2f}")
    print(f"mean effective N: {btest.eff_n.mean():.1f}, turnover: {btest['to'].mean():.2f}")
    print('test net Sharpe by year:',
          btest.net.groupby(btest.index.year).apply(
              lambda x: x.mean() / x.std(ddof=1) * np.sqrt(52) if len(x) > 4 else np.nan
          ).round(2).to_dict())

    # Plot: test equity + pi profile of the winner.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    show = {bk: ('#43d19e', 2.6), f'fixed{best_fixed}': ('#72b7ff', 1.6),
            'fixed20': ('#888888', 1.6), 'uniform': ('#b08cff', 1.2),
            'pow1.0': ('#ffc857', 1.2)}
    for key, (col, lw) in show.items():
        if key not in books:
            continue
        s = (1 + books[key][1].net).cumprod()
        axes[0].plot(s.index, s.values, color=col, lw=lw, label=key, zorder=5 if key == bk else 3)
    ub = frames['test'].groupby('date').r.mean()
    ub = ub[ub.index.isin(books['fixed20'][1].index)]
    axes[0].plot((1 + ub).cumprod(), color='crimson', ls='--', lw=1.2, label='universe EW (gross)')
    axes[0].set_title('测试净累计（10bps 单边，收盘代理）')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    om = implied_omega(kernel_pi(1.0))
    axes[1].plot(KS, om / om[0], 'o-', ms=3, color='#ffc857', label='幂衰减 α=1（参考）')
    axes[1].axhline(0.05, color='#888', ls=':', label='N=20 等权')
    axes[1].set_xlabel('排名 j'); axes[1].set_ylabel('相对权重 ω(j)/ω(1)')
    axes[1].set_title('混合方案隐含的排名衰减形状')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
    fig.suptitle(f'凯利混合 Top-K（验证集胜者：{best.label}）', fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / 'kelly_topk_blend.png', dpi=140, bbox_inches='tight')

    books[bk][1].to_csv(OUT / 'winner_test_weekly.csv')
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
