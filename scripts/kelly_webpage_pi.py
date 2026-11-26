"""Webpage-faithful Kelly pi over Top-K books (dashboard _kelly_control recipe).

The validation dashboard (dashboard/app.py:293 _kelly_control) sizes Top-10/20
books with rolling continuous Kelly: f = 0.5 * mean/var on the trailing 26
weeks of the book's own WEEKLY NET return (ddof=0), clamped to [0,1], applied
to the next week, warm-up weeks at full size; position = fraction of capital
in the book, rest cash.  That is portfolio-level sizing, not per-stock.

This script (1) replicates that readout on the deployed 3-seed fused arm,
(2) extends the same f_k to every k in 1..20 and normalises into blend
weights pi_k = f_k / sum_k f_k -> per-stock weights omega(j) = sum_{k>=j}
pi_k / k (the user's original construction, now with the webpage's pi), and
(3) numerically checks the fairness uniqueness theorem:

  with genuine EW top-k books, the ONLY pi giving equal stock weights is
  e_20; and the only non-negative within-book weights v_k(.) with uniform pi
  giving equal weights are the degenerate single-stock books v_k = e_k
  (forced by the tail constraints from j=20 downwards), at which point pi IS
  the per-stock weight vector and the top-k scaffolding is void.

Accounting: replication panel uses longonly_topn_sweep.book (dashboard-style);
the blend and its fixed-N baselines use the kelly_topk_blend engine (drift,
10bps on buys+sells) so paired comparisons are apples-to-apples.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longonly_topn_sweep import SPLITS, book, perf  # noqa: E402
from longonly_topn_ensemble import fused_frame  # noqa: E402
from kelly_topk_blend import blended_book, implied_omega, KMAX, KS  # noqa: E402

OUT = Path('outputs/kelly_webpage_pi')
W = 26      # dashboard window
HALF = True # dashboard half-Kelly


def load():
    p = {}
    for split, fname in SPLITS.items():
        q = fused_frame(fname)
        p[split] = q
    return p


def kelly_pos(r, window=W, half=HALF):
    """Dashboard formula: f = 0.5*mean/var trailing window, clamp [0,1],
    applied next week; warm-up full size."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    pos = np.ones(n)
    for i in range(window, n):
        w = r[i - window:i]
        var = w.var(ddof=0)
        fc = w.mean() / var if var > 1e-12 else 0.
        if half:
            fc *= 0.5
        pos[i] = min(max(fc, 0.0), 1.0)
    return pos


def series_stats(x):
    x = pd.Series(x).dropna()
    eq = (1 + x).cumprod()
    return dict(sharpe=x.mean() / x.std(ddof=1) * np.sqrt(52) if x.std(ddof=1) > 0 else 0.,
                ann=eq.iloc[-1] ** (52 / len(x)) - 1,
                maxdd=(eq / eq.cummax() - 1).min(), avg=1e4 * x.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    frames = load()
    by_date, alldates = {}, []
    for split in SPLITS:
        for d, g in frames[split].groupby('date'):
            g = g.sort_values('rank')
            by_date[d] = g.assign(split=split)
            alldates.append(d)
    alldates = sorted(alldates)
    val_dates = [d for d in alldates if by_date[d].split.iloc[0] == 'validation']
    test_dates = [d for d in alldates if by_date[d].split.iloc[0] == 'test']
    # One fused frame across the timeline for book() (dashboard-style series).
    full = pd.concat([frames[s].assign(split=s) for s in SPLITS]).sort_values('date')

    # ---- (1) replicate the dashboard readout: direct vs Kelly, k=10/20 ----
    net = {k: book(full, k).net for k in KS}
    print(f'=== dashboard replication: f=0.5*mean/var, window={W}, net series ===')
    repl = {}
    for split, dts in (('validation', val_dates), ('test', test_dates)):
        for k in (10, 20):
            r = net[k].reindex(dts).fillna(0.)
            pos = kelly_pos(r.to_numpy())
            cont = pos * r.to_numpy()
            repl[(split, k)] = (r.to_numpy(), pos, cont)
            sd, sc = series_stats(r), series_stats(cont)
            print(f'{split:10s} Top-{k:2d}: direct sharpe={sd["sharpe"]:5.2f} ann={sd["ann"]:7.1%} | '
                  f'kelly sharpe={sc["sharpe"]:5.2f} ann={sc["ann"]:7.1%} maxdd={sc["maxdd"]:7.1%} '
                  f'avg_pos={pos.mean():4.2f} cash_wks={float((pos < 0.999).mean()):4.2f}')

    # ---- (2) blend: pi_k = f_k / sum f_k over k=1..20, per week ----
    # f_k(t) uses only the W weeks strictly before t (dashboard timing),
    # warm-up weeks (i < W) use uniform pi.
    frames_net = pd.DataFrame({k: net[k] for k in KS}).reindex(alldates).fillna(0.)
    pi_by_date = {}
    for i, d in enumerate(alldates):
        if i < W:
            pi_by_date[d] = np.full(KMAX, 1. / KMAX)   # warm-up: uniform
            continue
        hist = frames_net.loc[alldates[i - W:i]]
        m, var = hist.mean().to_numpy(), hist.var(ddof=0).to_numpy()
        f = np.clip(0.5 * m / np.where(var > 1e-12, var, np.inf), 0., 1.)
        pi_by_date[d] = f / f.sum() if f.sum() > 0 else np.full(KMAX, 1. / KMAX)

    def pi_fn(d):
        return pi_by_date.get(d)

    bv = blended_book(by_date, val_dates, pi_fn, 'webpage_pi')
    bt = blended_book(by_date, test_dates, pi_fn, 'webpage_pi')
    b20v = blended_book(by_date, val_dates, lambda d: np.eye(KMAX)[19], 'fixed20')
    b20t = blended_book(by_date, test_dates, lambda d: np.eye(KMAX)[19], 'fixed20')

    print('\n=== blend pi_k = f_k / sum f_k (k=1..20), engine accounting ===')
    for name, b, b20 in (('validation', bv, b20v), ('test', bt, b20t)):
        q, q20 = perf(b), perf(b20)
        d = (b.net - b20.net).dropna()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        print(f'{name:10s} webpage-pi sharpe={q["sharpe"]:5.2f} ann={q["annual"]:7.1%} '
              f'maxdd={q["maxdd"]:7.1%} excess={q["excess_bps"]:6.1f}bps '
              f'effN={b.eff_n.mean():5.1f} turn={q["turnover"]:4.2f} | '
              f'fixed20 sharpe={q20["sharpe"]:5.2f} | paired {1e4 * d.mean():+6.1f}bps/wk t={t:5.2f}')
    pi_test = np.stack([pi_by_date[d] for d in test_dates])
    print('test mean pi by k:', ' '.join(f'{x:.2f}' for x in pi_test.mean(axis=0)))
    print(f'test mean pi mass k<=5: {pi_test[:, :5].sum(axis=1).mean():.2f}, '
          f'k>=16: {pi_test[:, 15:].sum(axis=1).mean():.2f}')

    # ---- (3) fairness uniqueness checks (numeric) ----
    print('\n=== fairness uniqueness checks ===')
    uni = np.full(KMAX, 1. / KMAX)
    om = implied_omega(uni)
    print(f'uniform pi, genuine EW books: omega(1)={om[0]:.3f} omega(10)={om[9]:.4f} '
          f'omega(20)={om[19]:.4f}  (harmonic decay, NOT equal)')
    flat_pi = np.zeros(KMAX); flat_pi[19] = 1.
    print('pi giving exactly equal weights with genuine EW books: '
          f'unique solution is e_20 -> omega = {np.round(implied_omega(flat_pi)[:3], 4)}...')
    # Greedy solve of the tail constraints sum_{k>=j} v_k(j) = 1, v >= 0,
    # book budgets sum_{j<=k} v_k(j) = 1: forced from j=20 downwards.
    v = np.zeros((KMAX, KMAX))
    budget = np.ones(KMAX)
    for j in range(KMAX, 0, -1):
        need = 1.0
        for k in range(j, KMAX + 1):
            take = min(need, budget[k - 1])
            v[k - 1, j - 1] = take
            need -= take
            budget[k - 1] -= take
    diag = np.allclose(v, np.eye(KMAX))
    print(f'non-negative within-book weights with uniform pi -> equal stock weights: '
          f'unique solution is single-stock books v_k = e_k: {diag}')

    bt.to_csv(OUT / 'webpage_pi_test_weekly.csv')
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
