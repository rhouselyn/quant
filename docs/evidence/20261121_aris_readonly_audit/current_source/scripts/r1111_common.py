"""Shared instruments for the research_20261111 batch (§5.1 of the protocol).

Fixes over exp580_common (§5.1.5):
  * moving-block bootstrap draws ceil(N/L) blocks and truncates to exactly N
    observations (the old code drew N-L+1 blocks, inflating a 49-week series to
    ~336 weeks and overstating CI width);
  * Newey-West (lag 5) robust t as the labelled robust column -- the old t was
    a plain mean test;
  * yearly tables assign a weekly proxy return to the year of its EXIT date
    (§5.1.2), never the signal year.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/research_20261111'
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPS = 5000
NW_LAG = 5


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def moving_block_bootstrap(values, blocks=(8, 4, 13), reps=BOOTSTRAP_REPS,
                           seed=BOOTSTRAP_SEED, dates=None):
    """Corrected moving-block bootstrap CI for the mean of a weekly series.

    For each block length L: draw ceil(N/L) start positions uniformly with
    replacement, concatenate the length-L chunks, and truncate to exactly N
    observations.  Every statistic shares the same drawn indices across arms
    (the caller passes paired series separately; use ``paired_stats`` which
    draws once per call and reuses indices for both legs via the diff).
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if dates is not None:
        dates = pd.DatetimeIndex(dates)
        if len(dates) != len(values):
            raise ValueError('dates and values must have equal length')
        dates = dates[finite]
    values = values[finite]
    n = len(values)
    out = {'n': n}
    rng = np.random.default_rng(seed)
    for L in blocks:
        if n < 2 * L:
            out[f'L{L}'] = dict(lo=float('nan'), hi=float('nan'),
                                note=f'series too short for L={L}')
            continue
        n_blocks = int(np.ceil(n / L))
        possible = np.arange(n - L + 1)
        if dates is not None:
            possible = possible[(dates[L-1:] - dates[:n-L+1]).days == 7*(L-1)]
        if len(possible) == 0:
            out[f'L{L}'] = dict(lo=float('nan'), hi=float('nan'),
                                note='no contiguous blocks')
            continue
        starts = rng.choice(possible, size=(reps, n_blocks))
        means = np.empty(reps)
        for i in range(reps):
            idx = (starts[i][:, None] + np.arange(L)[None, :]).ravel()[:n]
            means[i] = values[idx].mean()
        out[f'L{L}'] = dict(lo=float(np.quantile(means, .025)),
                            hi=float(np.quantile(means, .975)))
    return out


def newey_west_t(diff, lag=NW_LAG):
    """NW (lag L) t for the mean of a weekly paired series."""
    x = np.asarray(diff, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n <= 2:
        return float('nan')
    mu = x.mean()
    e = x - mu
    gamma0 = float(np.dot(e, e) / n)
    total = gamma0
    for l in range(1, min(lag, n - 1) + 1):
        gamma = float(np.dot(e[l:], e[:-l]) / n)
        weight = 1.0 - l / (lag + 1.0)
        total += 2.0 * weight * gamma
    se = np.sqrt(total / n)
    return float(mu / se) if se > 0 else float('nan')


def paired_stats(candidate_net, control_net, dates=None, label='', periods_per_year=52):
    """The batch-standard paired table: mean bps/wk, NW t, corrected CIs (three
    block lengths), win rate, drop-max-week and drop-single-year sensitivities."""
    cand = np.asarray(candidate_net, dtype=float)
    ctrl = np.asarray(control_net, dtype=float)
    diff = cand - ctrl
    finite = np.isfinite(diff)
    d = diff[finite]
    n = len(d)
    valid_dates = pd.DatetimeIndex(dates)[finite] if dates is not None else None
    boot = moving_block_bootstrap(d, dates=valid_dates)
    nw = newey_west_t(d)
    out = dict(
        label=label, weeks=n,
        mean_bps=float(d.mean()) * 1e4 if n else float('nan'),
        nw_t=float(nw),
        ci_L8=boot.get('L8'), ci_L4=boot.get('L4'), ci_L13=boot.get('L13'),
        win_rate=float((d > 0).mean()) if n else float('nan'),
        cand_total=float(np.prod(1 + cand[finite]) - 1) if n else float('nan'),
        ctrl_total=float(np.prod(1 + ctrl[finite]) - 1) if n else float('nan'),
        cand_ann=float(np.prod(1 + cand[finite]) ** (periods_per_year / n) - 1) if n else float('nan'),
        ctrl_ann=float(np.prod(1 + ctrl[finite]) ** (periods_per_year / n) - 1) if n else float('nan'),
    )
    if n > 2:
        worst = int(np.argmax(np.abs(d)))
        keep = np.ones(n, dtype=bool)
        keep[worst] = False
        out['drop_max_week_bps'] = float(d[keep].mean()) * 1e4
    if dates is not None and n > 52:
        frame = pd.DataFrame(dict(date=pd.to_datetime(list(dates))))
        frame = frame.iloc[np.flatnonzero(finite)].copy()
        frame['d'] = d
        years = frame.date.dt.year
        drop_year = {}
        for y, group in frame.groupby(years):
            drop_year[int(y)] = float(group.d.mean()) * 1e4
        out['by_year_bps'] = drop_year
        worst_year = max(drop_year, key=lambda y: abs(drop_year[y]))
        keep = years != worst_year
        out['drop_worst_year'] = dict(year=int(worst_year),
                                      remaining_mean_bps=float(frame[keep].d.mean()) * 1e4)
    return out


def perf_summary(net, periods_per_year=52):
    r = np.asarray(net, dtype=float)
    r = r[np.isfinite(r)]
    if not len(r):
        return dict(weeks=0)
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1., equity])[1:]
    std = np.std(r, ddof=1) if len(r) > 1 else 0.
    worst10 = float(np.mean(np.sort(r)[:max(1, int(np.ceil(0.1 * len(r))))]))
    return dict(weeks=int(len(r)), total=float(equity[-1] - 1),
                ann=float(equity[-1] ** (periods_per_year / len(r)) - 1),
                sharpe=float(np.mean(r) / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.,
                vol=float(std * np.sqrt(periods_per_year)),
                max_drawdown=float(-np.min(equity / peak - 1)),
                worst_week=float(r.min()), worst10_avg=float(worst10))


def yearly_table(net_series, exit_dates, leg, experiment_id, control_id='canonical',
                 phase='dev', cost_scenario='main', seed_or_ensemble='s42_ens234',
                 evidence='dev', periods_per_year=52):
    """§5.1.2 yearly proxy table: each weekly return is assigned to the year of
    its EXIT date; intra-year drawdown restarts from the last year-end."""
    frame = pd.DataFrame(dict(date=pd.to_datetime(list(exit_dates)), net=np.asarray(net_series, float)))
    frame = frame.dropna().sort_values('date')
    frame['year'] = frame.date.dt.year
    rows = []
    for year, group in frame.groupby('year'):
        p = perf_summary(group.net, periods_per_year)
        # intra-year drawdown from year-end reset
        eq = np.cumprod(1 + group.net)
        peak = np.maximum.accumulate(np.r_[1., eq])[1:]
        rows.append(dict(experiment_id=experiment_id, control_id=control_id,
                         phase=phase, seed_or_ensemble=seed_or_ensemble,
                         cost_scenario=cost_scenario, year=int(year), leg=leg,
                         evidence_level=evidence,
                         start_at=str(group.date.min().date()),
                         end_at=str(group.date.max().date()),
                         n_weeks=int(len(group)), coverage=float(len(group)),
                         return_pp=round(p['total'] * 100, 3),
                         sharpe=round(p['sharpe'], 3), volatility=round(p['vol'], 4),
                         drawdown=round(p['max_drawdown'], 4),
                         worst10_avg=round(p['worst10_avg'], 4),
                         missing_reason=''))
    return rows


def legacy_weekly(curve):
    """Extract the weekly net book series from a long_only_backtest curve."""
    return pd.DataFrame(dict(date=pd.to_datetime(curve.date),
                             net=curve.long_net_return,
                             turnover=curve.long_turnover))


def log_trial(trial_id, **fields):
    """Append one row to trials.csv."""
    path = OUT / 'trials.csv'
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    row = dict(trial_id=trial_id, **fields)
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(path, index=False)
    return row
