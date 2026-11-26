"""Shared helpers for the experiment-580 protocol (D0 / U1 / R0-R2).

Everything here is read-only with respect to existing inputs: it hashes them,
writes protocol/metadata files, and computes paired statistics with the
pre-registered block bootstrap (8-week blocks, 5,000 draws, seed 42).
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / 'outputs/exp580'

# Pre-registered defaults from docs/experiment_handoff_580_risk_embedding.md.
BOOTSTRAP_SEED = 42
BOOTSTRAP_BLOCKS = 8
BOOTSTRAP_REPS = 5000
COST_BPS = 10.
LONG_TOP_N = 20
RISK_CONTROL_TOP_N = 40

# D0 tolerance and the fixed reconciliation anchors + stocks.
SCORE_ATOL = 1e-5
D0_ANCHORS = [950, 970, 990, 1010, 1030, 1050, 1070, 1090]
D0_STOCK_SEED = 42
D0_N_STOCKS = 10
FUSION_STOCKS = 3


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def hash_inputs(paths):
    """Content hash per input; missing files are recorded, never skipped silently."""
    out = {}
    for path in paths:
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        key = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
        if p.is_file():
            out[key] = dict(sha256=sha256(p), bytes=p.stat().st_size)
        elif p.is_dir():
            listed = sorted(x for x in p.rglob('*') if x.is_file())
            digest = hashlib.sha256()
            for item in listed:
                digest.update(item.relative_to(p).as_posix().encode())
                digest.update(sha256(item).encode())
            out[key] = dict(sha256=digest.hexdigest(), files=len(listed),
                            bytes=sum(x.stat().st_size for x in listed))
        else:
            out[key] = dict(missing=True)
    return out


def git_provenance():
    def run(*args):
        try:
            return subprocess.run(['git', *args], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:                                     # noqa: BLE001
            return ''
    status = run('status', '--porcelain')
    return dict(commit=run('rev-parse', 'HEAD'),
                branch=run('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty_files=[line[3:] for line in status.splitlines()] if status else [],
                dirty_count=len(status.splitlines()) if status else 0)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def write_protocol(out_dir, **fields):
    """Write protocol.json before any return is read (§0.2 item 5)."""
    payload = dict(created_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat(),
                   git=git_provenance())
    payload.update(fields)
    path = Path(out_dir) / 'protocol.json'
    write_json(path, payload)
    return payload


def block_bootstrap_ci(values, blocks=BOOTSTRAP_BLOCKS, reps=BOOTSTRAP_REPS,
                       seed=BOOTSTRAP_SEED, level=.95):
    """95% CI for the mean of a contiguous weekly series via block resampling.

    Blocks are drawn with replacement over the *same* date ordering for every
    arm (§0.2 item 6), which is why the caller only hands in the paired series
    and the bootstrap is applied to it directly: resampling the pair preserves
    both the cross-arm covariance and the serial dependence inside a block.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < blocks * 2:
        return dict(mean=float(values.mean()) if n else float('nan'), lo=float('nan'),
                    hi=float('nan'), n=n, note='too few weeks for a block bootstrap')
    starts = np.arange(0, n - blocks + 1)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(starts), size=(reps, len(starts)))
    means = np.empty(reps)
    for i in range(reps):
        idx = (starts[draws[i]][:, None] + np.arange(blocks)[None, :]).ravel()
        idx = idx[idx < n]
        means[i] = values[idx].mean()
    alpha = (1 - level) / 2
    return dict(mean=float(values.mean()), lo=float(np.quantile(means, alpha)),
                hi=float(np.quantile(means, 1 - alpha)), n=n, blocks=blocks, reps=reps)


def paired_summary(candidate_net, control_net, dates=None, periods_per_year=52,
                   label='candidate-control'):
    """Net difference in bps/week with the pre-registered CI and t statistic."""
    candidate = np.asarray(candidate_net, dtype=float)
    control = np.asarray(control_net, dtype=float)
    if len(candidate) != len(control):
        raise ValueError('paired arms must share the same week vector')
    diff = candidate - control
    ci = block_bootstrap_ci(diff)
    finite = np.isfinite(diff)
    n = int(finite.sum())
    sd = float(np.std(diff[finite], ddof=1)) if n > 1 else float('nan')
    tstat = float(np.mean(diff[finite]) / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float('nan')
    half = n // 2
    h1 = float(np.mean(diff[finite][:half])) * 1e4 if half else float('nan')
    h2 = float(np.mean(diff[finite][half:])) * 1e4 if n - half else float('nan')
    out = dict(label=label, weeks=n, mean_bps=float(np.mean(diff[finite])) * 1e4,
               ci_lo_bps=ci['lo'] * 1e4, ci_hi_bps=ci['hi'] * 1e4, t=tstat,
               ci_bootstrap_weeks=ci.get('n'),
               half1_bps=h1, half2_bps=h2, win_rate=float(np.mean(diff[finite] > 0)) if n else float('nan'),
               candidate_total=float(np.prod(1 + candidate[finite]) - 1),
               control_total=float(np.prod(1 + control[finite]) - 1),
               candidate_ann=float(np.prod(1 + candidate[finite]) ** (periods_per_year / n) - 1),
               control_ann=float(np.prod(1 + control[finite]) ** (periods_per_year / n) - 1))
    if dates is not None:
        frame = pd.DataFrame(dict(date=pd.to_datetime(list(dates)), diff=diff)).dropna()
        out['years'] = {str(y): dict(weeks=int(len(g)), mean_bps=float(g['diff'].mean() * 1e4))
                        for y, g in frame.groupby(frame.date.dt.year)}
    return out


def perf_summary(net_returns, periods_per_year=52):
    r = np.asarray(net_returns, dtype=float)
    r = r[np.isfinite(r)]
    if not len(r):
        return dict(weeks=0)
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1., equity])[1:]
    std = np.std(r, ddof=1) if len(r) > 1 else 0.
    return dict(weeks=int(len(r)), total=float(equity[-1] - 1),
                ann=float(equity[-1] ** (periods_per_year / len(r)) - 1),
                sharpe=float(np.mean(r) / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.,
                vol=float(std * np.sqrt(periods_per_year)),
                max_drawdown=float(np.min(equity / peak - 1)),
                worst_week=float(r.min()), best_week=float(r.max()))


def top_n_book(pred, top_n=20, cost_bps=COST_BPS, periods_per_year=52):
    """Equal-weight Top-N net book; the single book used by every experiment arm.

    Thin wrapper over :func:`quant_mvp.long_only.long_only_backtest` so the
    backtest implementation itself is never forked per experiment.
    """
    from quant_mvp.long_only import long_only_backtest
    return long_only_backtest(pred, int(top_n), float(cost_bps), periods_per_year)


def weekly_net(curve):
    return pd.DataFrame(dict(date=pd.to_datetime(curve.date),
                             net=curve.long_net_return,
                             gross=curve.long_gross_return,
                             turnover=curve.long_turnover))
