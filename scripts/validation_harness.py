"""Priority-6 validation harness: DSR, PBO/CSCV and weekly block bootstrap.

Reads dashboard-ready books (long_only_curve.csv), so it is zero-GPU and works
on any finished arm.  The goal is to stop treating a validation/test Sharpe as
evidence without accounting for the number of trials and weekly autocorrelation.

Usage:
  python scripts/validation_harness.py
  python scripts/validation_harness.py --runs merge_abl2000_base_3seed merge_m1_marketfilm_3seed ...
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [
    'merge_abl2000_base_3seed',
    'merge_m1_marketfilm_3seed',
    'merge_f1_industryrel_3seed',
    'merge_m1f1_combined_3seed',
    'merge_m2_crossstock_3seed',
    'merge_m2b_crossstock_open_3seed',
]


def load_curve(run):
    c = pd.read_csv(ROOT / 'outputs' / run / 'long_only_curve.csv', parse_dates=['date'])
    c = c.set_index('date').sort_index()
    c['excess'] = c.long_net_return - c.benchmark_net_return
    return c


def weekly_sharpe(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / (x.std(ddof=1) + 1e-15))


def annual_sharpe(x):
    return weekly_sharpe(x) * math.sqrt(52)


def perf(x):
    x = np.asarray(x, dtype=float)
    eq = np.cumprod(1 + x)
    return dict(mean_bps=float(x.mean() * 1e4),
                ann=float(eq[-1] ** (52 / len(x)) - 1),
                sharpe=annual_sharpe(x), mdd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                weeks=len(x))


def deflated_sharpe(r, trial_sr, n_trials=None):
    """Bailey & Lopez de Prado DSR.  r and trial_sr are per-week Sharpe."""
    r = np.asarray(r, dtype=float)
    sr = weekly_sharpe(r)
    T = len(r)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))
    N = int(n_trials or len(trial_sr))
    var_sr = float(np.var(trial_sr, ddof=1)) if len(trial_sr) > 1 else 0.0
    gamma = 0.5772156649015329
    if N > 1 and var_sr > 0:
        sr0 = math.sqrt(var_sr) * (
            (1 - gamma) * norm.ppf(1 - 1 / N) + gamma * norm.ppf(1 - 1 / (N * math.e)))
    else:
        sr0 = 0.0
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
    dsr = float(norm.cdf((sr - sr0) * math.sqrt(max(T - 1, 1)) / denom))
    psr = float(norm.cdf(sr * math.sqrt(max(T - 1, 1)) / denom))
    return dict(sr_week=sr, sr_ann=sr * math.sqrt(52), sr0_week=sr0,
                sr0_ann=sr0 * math.sqrt(52), skew=g3, kurt=g4, n_trials=N,
                var_trial_sr=var_sr, psr=psr, dsr=dsr)


def pbo_cscv(R, n_blocks=16):
    """CSCV PBO.  R: [T, M] net long returns, columns are strategies.
    Rank is ascending (1 = worst); lambda<=0 means OOS below median."""
    T, M = R.shape
    blocks = np.array_split(np.arange(T), n_blocks)
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    below, selected = 0, []
    for combo in combos:
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks)
                                  if i not in combo])
        is_sr = R[is_idx].mean(0) / (R[is_idx].std(0, ddof=1) + 1e-15)
        oos_sr = R[oos_idx].mean(0) / (R[oos_idx].std(0, ddof=1) + 1e-15)
        best = int(np.argmax(is_sr))
        rank = int((oos_sr < oos_sr[best]).sum() + 1)  # 1 = worst
        lam = math.log(rank / (M + 1 - rank))
        if lam <= 0:
            below += 1
        selected.append(best)
    counts = {i: int(selected.count(i)) for i in range(M)}
    return dict(pbo=below / len(combos), n_combos=len(combos),
                n_blocks=n_blocks, selected_counts=counts)


def block_bootstrap(r, block=8, reps=5000, seed=0):
    r = np.asarray(r, dtype=float)
    T = len(r)
    n_blocks = int(np.ceil(T / block))
    rng = np.random.default_rng(seed)
    means, sharpes = [], []
    for _ in range(reps):
        starts = rng.integers(0, T, n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
        x = r[idx]
        means.append(x.mean())
        sharpes.append(weekly_sharpe(x) * math.sqrt(52))
    means = np.asarray(means)
    sharpes = np.asarray(sharpes)
    return dict(block=block,
                mean_bps=float(r.mean() * 1e4),
                mean_ci=[float(np.percentile(means, 5) * 1e4),
                         float(np.percentile(means, 95) * 1e4)],
                sharpe_ci=[float(np.percentile(sharpes, 5)),
                           float(np.percentile(sharpes, 95))],
                p_mean_le0=float((means <= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--out', default='outputs/validation_harness')
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    curves = {}
    for run in args.runs:
        p = ROOT / 'outputs' / run / 'long_only_curve.csv'
        if not p.exists():
            print(f'skip (no curve): {run}')
            continue
        curves[run] = load_curve(run)
    if not curves:
        raise SystemExit('no curves found')

    dates = None
    for c in curves.values():
        dates = c.index if dates is None else dates.intersection(c.index)
    dates = dates.sort_values()
    excess = pd.DataFrame({k: v.loc[dates, 'excess'] for k, v in curves.items()})
    net = pd.DataFrame({k: v.loc[dates, 'long_net_return'] for k, v in curves.items()})
    print(f'common window {dates.min().date()} .. {dates.max().date()} ({len(dates)} weeks)')

    rows, dsr_rows = [], []
    trial_sr = [weekly_sharpe(excess[k].to_numpy()) for k in excess.columns]
    for i, run in enumerate(excess.columns):
        r = excess[run].to_numpy()
        p = perf(net[run].to_numpy())
        d = deflated_sharpe(r, trial_sr, n_trials=len(trial_sr))
        d20 = deflated_sharpe(r, trial_sr, n_trials=20)
        rows.append(dict(run=run, **p, excess_bps=float(r.mean() * 1e4),
                         excess_t=float(r.mean() / (r.std(ddof=1) / math.sqrt(len(r)))),
                         dsr6=d['dsr'], dsr20=d20['dsr'], psr=d['psr'],
                         skew=d['skew'], kurt=d['kurt']))
        dsr_rows.append(dict(run=run, **{k: v for k, v in d.items() if k != 'n_trials'}))

    R = net.to_numpy()
    pbo = pbo_cscv(R, n_blocks=16)
    boot = {k: [block_bootstrap(excess[k].to_numpy(), b) for b in (4, 8, 13)]
            for k in excess.columns}

    tbl = pd.DataFrame(rows)
    print('\n=== per-arm ===')
    print(tbl[['run', 'mean_bps', 'ann', 'sharpe', 'mdd', 'excess_bps', 'excess_t',
               'psr', 'dsr6', 'dsr20', 'skew', 'kurt']].round(3).to_string(index=False))
    print('\n=== PBO/CSCV (net long return) ===')
    print(json.dumps(pbo, indent=1))
    print('\n=== block bootstrap (excess, 5-95% CI) ===')
    for run in excess.columns:
        for b in boot[run]:
            print(f"{run:36s} L={b['block']:2d}  mean {b['mean_bps']:+6.1f}bps "
                  f"CI[{b['mean_ci'][0]:+6.1f},{b['mean_ci'][1]:+6.1f}]  "
                  f"Sharpe CI[{b['sharpe_ci'][0]:.2f},{b['sharpe_ci'][1]:.2f}]  "
                  f"p(mean<=0)={b['p_mean_le0']:.3f}")

    tbl.to_csv(out / 'dsr_pbo_summary.csv', index=False)
    pd.DataFrame(dsr_rows).to_csv(out / 'dsr_detail.csv', index=False)
    (out / 'pbo.json').write_text(json.dumps(pbo, indent=1), encoding='utf-8')
    (out / 'bootstrap.json').write_text(json.dumps(boot, indent=1), encoding='utf-8')
    print('\nwrote', out)


if __name__ == '__main__':
    main()
