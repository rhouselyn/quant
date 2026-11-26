"""Incremental (telescoping) slot sizing: strip top-(k-1) from top-k, size by
the k-th slot's own volatility / Kelly ratio.

Exact algebra (no estimation): with r_k = (1/k) sum_{j<=k} x_j,

    x_k = k * r_k - (k-1) * r_{k-1}            (the k-th stock's own return)
    r_k - r_{k-1} = (x_k - r_{k-1}) / k        (marginal vs the existing book)

so the user's "剥离" is exact — and adds no information beyond the stocks' own
returns.  What it DOES give is SLOT-level trailing statistics (mean and
variance of whatever stock held rank k), i.e. the model's per-depth precision,
and sizing on them produces weights that need NOT be monotone in rank — the
first scheme outside the rank-decay family (kelly_topk_blend showed every
membership-vote blend is monotone; monotone weights are unreachable by any
non-negative pi).

Sizing rules tested (trailing H weeks, strictly past, isotonic-decreasing slot
mean as in dynamic_topk_sizing):
- invvol:    w_k ~ 1/sd(x_k)                       (rank-slot risk parity)
- margvol:   w_k ~ 1/sd(x_k - r_{k-1})             (vs head-book hedge)
- kelly:     w_k ~ 0.5 * iso_mu_k / var_k          (half Kelly per slot)
- kelly_raw: w_k ~ 0.5 * raw_mu_k / var_k          (no monotone constraint)
Baselines: EW top-20 / top-10 through the same engine accounting.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import perf  # noqa: E402
from kelly_topk_blend import load_fused, step, KMAX, KS  # noqa: E402
from dynamic_topk_sizing import pava_decreasing  # noqa: E402

OUT = Path('outputs/incremental_slot_sizing')
H = 52


def slot_frames(R):
    """x_k = k*r_k - (k-1)*r_{k-1} (own return); m_k = x_k - r_{k-1} (marginal)."""
    X = R.mul(KS) - R.shift(axis=1).fillna(0.).mul(KS - 1)
    Rprev = R.shift(axis=1).fillna(0.)
    M = X - Rprev
    return X, M


def rank_weight_book(by_date, dates, omega_fn, label):
    """Engine accounting with arbitrary (possibly non-monotone) per-rank
    weights omega(j); omega_fn(d) -> array of KMAX >= 0 summing to 1."""
    prev, rows = {}, []
    for d in dates:
        om = omega_fn(d)
        if om is None:
            continue
        g = by_date[d]
        names = g.symbol.tolist()
        rets = dict(zip(names, g.r.fillna(0.)))
        target = {s: float(w) for s, w in zip(names[:KMAX], om)}
        gross, net, to, prev = step(prev, target, rets)
        rows.append(dict(date=d, net=net, excess=net - float(g.r.mean()),
                         to=to, eff_n=1. / np.sum(om ** 2),
                         n_mono=int(np.sum(np.diff(om) > 1e-9)),
                         strategy=label))
    return pd.DataFrame(rows).set_index('date')


def omega_factory(X, M, R, dates, rule):
    """Trailing-H slot stats -> per-rank weights (strictly past)."""
    def fn(d):
        i = dates.index(d)
        if i < H:
            return None
        hist = X.iloc[i - H:i]
        mu_raw = hist.mean().to_numpy()
        var = hist.var(ddof=1).to_numpy()
        if rule == 'invvol':
            s = np.sqrt(var)
            w = 1. / np.maximum(s, 1e-12)
        elif rule == 'margvol':
            s = np.sqrt(M.iloc[i - H:i].var(ddof=1).to_numpy())
            w = 1. / np.maximum(s, 1e-12)
        elif rule == 'kelly':
            mu = pava_decreasing(mu_raw, np.ones(KMAX))
            w = np.clip(0.5 * mu / np.maximum(var, 1e-12), 0., None)
        else:                                   # kelly_raw
            w = np.clip(0.5 * mu_raw / np.maximum(var, 1e-12), 0., None)
        return w / w.sum() if w.sum() > 0 else np.full(KMAX, 1. / KMAX)
    return fn


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    frames, by_date, dates, R = load_fused()
    val_dates = [d for d in dates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in dates if by_date[d].split.iloc[0] == 'test']
    X, M = slot_frames(R)

    # Exactness checks of the identities.
    d0 = dates[len(dates) // 2]
    g = by_date[d0]
    x_direct = g.r.fillna(0.).to_numpy()[:KMAX]
    err = np.max(np.abs(X.loc[d0].to_numpy() - x_direct))
    naive = R.loc[d0, 2] - R.loc[d0, 1]
    print('=== identity checks (exact by construction) ===')
    print(f'max |k*r_k-(k-1)*r_(k-1) - x_k| over week {d0.date()}: {err:.2e}')
    print(f'naive r_2 - r_1 = {naive:+.4f} vs true x_2 = {x_direct[1]:+.4f} '
          f'(naive is (x2-x1)/2, contaminated by stock 1)')
    ok_b = np.allclose(R.loc[d0, 2] - R.loc[d0, 1], (x_direct[1] - R.loc[d0, 1]) / 2)
    print(f'marginal identity r_k - r_(k-1) = (x_k - r_(k-1))/k: {ok_b}')

    cand = {
        'ew20': ('EW top-20', lambda d: np.full(KMAX, 1. / KMAX)),
        'ew10': ('EW top-10', lambda d: np.append(np.full(10, .1), np.zeros(10))),
        'invvol': ('slot inverse-vol', omega_factory(X, M, R, dates, 'invvol')),
        'margvol': ('marginal inverse-vol', omega_factory(X, M, R, dates, 'margvol')),
        'kelly': ('slot half-Kelly (iso mu)', omega_factory(X, M, R, dates, 'kelly')),
        'kelly_raw': ('slot half-Kelly (raw mu)', omega_factory(X, M, R, dates, 'kelly_raw')),
    }

    print(f'\n=== readout (H={H}; kelly/invvol burn 52 val weeks) ===')
    books = {}
    for key, (label, fn) in cand.items():
        bv = rank_weight_book(by_date, val_dates, fn, key)
        bt = rank_weight_book(by_date, test_dates, fn, key)
        books[key] = (bv, bt)
    base = books['ew20']

    rows = []
    for key, (label, fn) in cand.items():
        bv, bt = books[key]
        for split, b in (('validation', bv), ('test', bt)):
            q = perf(b) if len(b) else None
            d = (b.net - base[0 if split == 'validation' else 1].net).dropna()
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 4 else np.nan
            rows.append(dict(rule=key, label=label, split=split, weeks=len(b),
                             sharpe=q['sharpe'] if q else np.nan,
                             ann=q['annual'] if q else np.nan,
                             maxdd=q['maxdd'] if q else np.nan,
                             excess_bps=q['excess_bps'] if q else np.nan,
                             turnover=q['turnover'] if q else np.nan,
                             eff_n=b.eff_n.mean() if len(b) else np.nan,
                             mono_viol=b.n_mono.mean() if len(b) else np.nan,
                             paired_bps=1e4 * d.mean(), t=t))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / 'slot_sizing.csv', index=False)
    cols = ['rule', 'split', 'weeks', 'sharpe', 'ann', 'maxdd', 'excess_bps',
            'turnover', 'eff_n', 'mono_viol', 'paired_bps', 't']
    print(tab[cols].round(3).to_string(index=False))

    # Weight profiles: non-monotonicity is the new content.
    print('\n=== mean omega by rank (test) ===')
    for key in ('invvol', 'kelly', 'kelly_raw'):
        fn = cand[key][1]
        prof = np.mean([fn(d) for d in test_dates], axis=0)
        print(f'{key:10s} ' + ' '.join(f'{w:.3f}' for w in prof[:10]) + ' | last10 sum '
              f'{prof[10:].sum():.2f}')
    print('\n=== slot trailing stats snapshot (test mid-point) ===')
    i = len(dates) - len(test_dates) + len(test_dates) // 2
    hist = X.iloc[i - H:i]
    mu, sd = hist.mean().to_numpy(), hist.std(ddof=1).to_numpy()
    print('slot mu (bps/wk): ' + ' '.join(f'{1e4*m:+.0f}' for m in mu[:10]))
    print('slot sd (bps/wk): ' + ' '.join(f'{1e4*s:.0f}' for s in sd[:10]))
    print('=> mu/sd by slot: ' + ' '.join(f'{m/s:.2f}' for m, s in zip(mu[:10], sd[:10])))

    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
