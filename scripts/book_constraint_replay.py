"""Replay the Top-20 book under selection constraints on frozen ens3 scores.

Zero training: the scores are the run's own ens3 predictions; only the book
construction changes.  Variants (greedy down the score ranking, add a name if
its cell still has capacity, stop at 20):

  raw        unconstrained Top-20 (parity check vs the run's long_only_curve.csv)
  ind2/ind3  at most 2/3 names per SW L1 industry
  liqcap8    at most 8 names per weekly liquidity tercile (amount percentile)
  ind2liq8   industry cap 2 AND liquidity-tercile cap 8
  liqfloor20 only names in the top 80% of weekly amount percentile, then Top-20

Accounting is replicated from ``long_only_backtest``: simple returns via
expm1, missing returns flat and counted, buy+sell turnover cost applied
multiplicatively, equal-weight benchmark net of its own weekly rebalance, and
the ``tradable`` entry filter (fillable Monday open) applied before ranking.

Pre-registered read: KEEP a constraint if the paired weekly net return vs raw
is >= +5 bps/week with t >= 1.0 and max drawdown not worse by more than 2pp.
Ledger §4 applies: bps/wk are instruments, not money - the head's tilt toward
thin names is itself the source of the raw book's excess, so read the absolute
excess alongside the paired diff.

Usage: python scripts/book_constraint_replay.py            # canonical + 1893 seeds
       python scripts/book_constraint_replay.py --only 580_monopen
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

RUNS = {
    '580_monopen': 'real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8_ens3',
    '1893_attn128_s42': 'real_hierarchical_1893_attn128_2021split_ens3',
    '1893_attn128_s43': 'real_hierarchical_1893_attn128_2021split_s43_ens3',
    '1893_attn128_s44': 'real_hierarchical_1893_attn128_2021split_s44_ens3',
}
VARIANTS = ('raw', 'ind2', 'ind3', 'liqcap8', 'ind2liq8', 'liqfloor20')
TOP_N, COST_BPS = 20, 10.0
OUT = ROOT / 'outputs/book_constraint_replay'


def performance(returns):
    r = np.asarray(returns, dtype=float)
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(equity)
    std = r.std(ddof=1)
    return dict(ann=float(equity[-1] ** (52 / len(r)) - 1),
                sharpe=float(r.mean() / std * np.sqrt(52)) if std > 1e-12 else 0.,
                maxdd=float((equity / peak - 1).min()),
                turnover=float(np.nan))  # turnover filled by caller


def tstat(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else float('nan')


def load_panel(run):
    """Tradable-filtered, score-sorted cross-sections with industry and liquidity."""
    run_dir = ROOT / 'outputs' / run
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
    pred = pd.read_parquet(run_dir / 'predictions.parquet')
    if 'tradable' in pred.columns:
        pred = pred[pred.tradable.fillna(False)]
    pred = pred[np.isfinite(pred.score)].copy()
    pred['date'] = pd.to_datetime(pred.date)
    universe_file = run_dir / 'universe.csv'
    if not universe_file.exists():
        universe_file = ROOT / cfg['universe_path']
    industry = pd.read_csv(universe_file)[['symbol', 'industry_id']]
    pred = pred.merge(industry, on='symbol', how='left')
    cache = pd.read_parquet(ROOT / cfg['cache_path'],
                            columns=['date', 'symbol', 'amount', 'observed'])
    cache = cache[cache.observed == 1][['date', 'symbol', 'amount']]
    cache['date'] = pd.to_datetime(cache.date)
    pred = pred.merge(cache, on=['date', 'symbol'], how='left')

    weeks = []
    for date, group in pred.groupby('date', sort=True):
        group = group.sort_values(['score', 'symbol'], ascending=[False, True])
        if group.empty or not np.isfinite(group.realized_return).any():
            continue
        pct = group.amount.rank(pct=True).to_numpy()
        weeks.append(dict(date=date, symbols=group.symbol.tolist(),
                          scores=group.score.to_numpy(),
                          logret=group.realized_return.to_numpy(dtype=float),
                          industry=group.industry_id.to_numpy(),
                          liq_pct=pct))
    return weeks


def select(variant, symbols, scores, industry, liq_pct):
    """Greedy constrained Top-20; falls back to score order if caps underfill."""
    n = len(symbols)
    limit = min(TOP_N, n)
    chosen = []

    def passes(idx, ind_count, liq_count):
        if variant in ('ind2', 'ind2liq8') and ind_count.get(industry[idx], 0) >= 2:
            return False
        if variant == 'ind3' and ind_count.get(industry[idx], 0) >= 3:
            return False
        if variant in ('liqcap8', 'ind2liq8'):
            bucket = 0 if not np.isfinite(liq_pct[idx]) else min(3, int(np.ceil(liq_pct[idx] * 3)))
            if liq_count.get(bucket, 0) >= 8:
                return False
        return True

    if variant == 'raw':
        return list(range(limit))
    if variant == 'liqfloor20':
        eligible = [i for i in range(n) if np.isfinite(liq_pct[i]) and liq_pct[i] >= .20]
        return eligible[:limit] if len(eligible) >= limit else \
            sorted(eligible + [i for i in range(n) if i not in set(eligible)])[:limit]
    ind_count, liq_count = {}, {}
    for i in range(n):
        if len(chosen) >= limit:
            break
        if passes(i, ind_count, liq_count):
            chosen.append(i)
            ind_count[industry[i]] = ind_count.get(industry[i], 0) + 1
            bucket = 0 if not np.isfinite(liq_pct[i]) else min(3, int(np.ceil(liq_pct[i] * 3)))
            liq_count[bucket] = liq_count.get(bucket, 0) + 1
    if len(chosen) < limit:  # relax caps rather than hold a smaller book
        chosen += [i for i in range(n) if i not in set(chosen)][:limit - len(chosen)]
    return chosen


def backtest(weeks, variant):
    previous, prev_bench = {}, {}
    rows = []
    for week in weeks:
        returns = {}
        for s, lr in zip(week['symbols'], week['logret']):
            r = np.expm1(lr)
            returns[s] = float(r) if np.isfinite(r) else 0.
        picked = select(variant, week['symbols'], week['scores'], week['industry'], week['liq_pct'])
        book = {week['symbols'][i]: 1 / len(picked) for i in picked}
        bench = {s: 1 / len(week['symbols']) for s in week['symbols']}

        def step(target, prev):
            keys = set(target) | set(prev)
            turnover = sum(max(target.get(s, 0) - prev.get(s, 0), 0) for s in keys) + \
                       sum(max(prev.get(s, 0) - target.get(s, 0), 0) for s in keys)
            gross = sum(w * returns.get(s, 0.) for s, w in target.items())
            net = (1 - turnover * COST_BPS / 1e4) * (1 + gross) - 1
            drift = {s: w * (1 + returns.get(s, 0.)) / (1 + gross) for s, w in target.items()}
            return gross, net, turnover, drift

        _, net, turnover, previous = step(book, previous)
        _, bench_net, _, prev_bench = step(bench, prev_bench)
        head_pct = [week['liq_pct'][i] for i in picked if np.isfinite(week['liq_pct'][i])]
        ind_weights = {}
        for i in picked:
            ind_weights[week['industry'][i]] = ind_weights.get(week['industry'][i], 0) + 1 / len(picked)
        rows.append(dict(date=week['date'], net=net, bench=bench_net, turnover=turnover,
                         industries=len(ind_weights),
                         hhi=sum(w * w for w in ind_weights.values()),
                         thin_half=float(np.mean([p < .5 for p in head_pct])) if head_pct else np.nan,
                         thin_decile=float(np.mean([p < .1 for p in head_pct])) if head_pct else np.nan))
    return pd.DataFrame(rows)


def evaluate_run(tag, run):
    run_dir = ROOT / 'outputs' / run
    weeks = load_panel(run)
    table, curves = [], {}
    for variant in VARIANTS:
        curve = backtest(weeks, variant)
        curves[variant] = curve
        perf = performance(curve.net)
        perf.update(turnover=float(curve.turnover.mean()),
                    excess_bps=float((curve.net - curve.bench).mean() * 1e4))
        raw = curves['raw']
        merged = curve[['date', 'net']].merge(raw[['date', 'net']], on='date', suffixes=('', '_raw'))
        diff = merged.net - merged.net_raw
        perf.update(diff_bps=float(diff.mean() * 1e4), t=tstat(diff), win=float((diff > 0).mean()),
                    industries=float(curve.industries.mean()), hhi=float(curve.hhi.mean()),
                    thin_half=float(curve.thin_half.mean()), thin_decile=float(curve.thin_decile.mean()))
        table.append(dict(variant=variant, weeks=len(curve), **perf))

    # parity check against the run's own engine curve
    parity = ''
    engine = run_dir / 'long_only_curve.csv'
    if engine.exists():
        ref = pd.read_csv(engine, parse_dates=['date'])
        merged = curves['raw'][['date', 'net']].merge(ref[['date', 'long_net_return']], on='date')
        parity = f'parity vs engine curve: max|dnet|={float((merged.net - merged.long_net_return).abs().max()):.2e}'

    tab = pd.DataFrame(table)
    tab.to_csv(OUT / f'{tag}.csv', index=False)
    print(f'\n===== {tag}  ({run})  {len(weeks)} weeks  {parity} =====')
    cols = ['variant', 'ann', 'sharpe', 'maxdd', 'turnover', 'excess_bps', 'diff_bps', 't', 'win',
            'industries', 'hhi', 'thin_half', 'thin_decile']
    print(tab[cols].round(4).to_string(index=False))

    yearly = []
    for variant in VARIANTS:
        curve = curves[variant].copy()
        curve['year'] = curve.date.dt.year
        raw = curves['raw'].copy()
        raw['year'] = raw.date.dt.year
        merged = curve[['date', 'net', 'year']].merge(raw[['date', 'net']], on='date', suffixes=('', '_raw'))
        for year, group in merged.groupby('year'):
            yearly.append(dict(variant=variant, year=int(year), bps=float((group.net - group.net_raw).mean() * 1e4)))
    frame = pd.DataFrame(yearly).pivot(index='year', columns='variant', values='bps')
    print('\n=== yearly paired net diff vs raw (bps/wk) ===')
    print(frame.round(1).to_string())
    frame.to_csv(OUT / f'{tag}_yearly.csv')
    return {variant: curves[variant][['date', 'net']].rename(columns={'net': variant}) for variant in VARIANTS}


def pool_seeds(frames):
    """Seed-average paired diff per variant across the three 1893 ens3 curves."""
    print('\n===== 1893 attn128: seed-average paired diff vs raw =====')
    rows = []
    for variant in VARIANTS:
        if variant == 'raw':
            continue
        merged = None
        for frame in frames:
            raw = frame['raw'][['date', 'raw']]
            part = frame[variant][['date', variant]].merge(raw, on='date')
            part['d'] = part[variant] - part['raw']
            part = part.set_index('date')[['d']]
            merged = part if merged is None else merged.join(part, how='inner', rsuffix='_x')
        avg = merged.mean(axis=1)
        rows.append(dict(variant=variant, bps=float(avg.mean() * 1e4), t=tstat(avg),
                         win=float((avg > 0).mean()), weeks=len(avg)))
        print(f'  {variant:10s} {rows[-1]["bps"]:+6.1f} bps/wk  t={rows[-1]["t"]:+.2f}  '
              f'win={rows[-1]["win"]:.0%}  ({len(avg)}w)')
    pd.DataFrame(rows).to_csv(OUT / '1893_attn128_pooled.csv', index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--only', default=None, help='comma list of run tags (default: all)')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tags = list(RUNS) if args.only is None else [t.strip() for t in args.only.split(',')]
    seed_frames = []
    for tag in tags:
        frames = evaluate_run(tag, RUNS[tag])
        if tag.startswith('1893_attn128'):
            seed_frames.append(frames)
    if seed_frames:
        pool_seeds(seed_frames)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
