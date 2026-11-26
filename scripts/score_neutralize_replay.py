"""Replay the Top-20 book on neutralized versions of the frozen ens3 score.

Zero-training probe for the output-side style lever: per week, remove a
component from the score and re-select the book.  If a transform already hurts
the book at replay time, the training-side equivalent (e.g. a style-exposure
eta2 penalty, which forces the model to express alpha without that component)
is unlikely to pay for the same reason the cell-balance arm did not.

Transforms (per week, on the tradable-filtered cross-section):

  raw              score as produced (parity check vs the engine curve)
  ind_demean       score - week x industry mean
  ind_z            within-industry z-score
  size_resid       residual on [1, rank-z log_amount_20w]
  style_resid      residual on [1, rank-z 7 style proxies] (global)
  ind_style_resid  same projection fit within each industry

Accounting matches ``long_only_backtest`` (same as book_constraint_replay).
Pre-registered read: KEEP a transform if paired net vs raw is >= +5 bps/week
with t >= 1.0 and max drawdown not worse by more than 2pp.

Usage: python scripts/score_neutralize_replay.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from quant_mvp.style import STYLE_COLUMNS, design_matrix
from book_constraint_replay import RUNS, performance, tstat  # noqa: E402

TOP_N, COST_BPS = 20, 10.0
OUT = ROOT / 'outputs/score_neutralize_replay'
TRANSFORMS = ('raw', 'ind_demean', 'ind_z', 'size_resid', 'style_resid', 'ind_style_resid')


def load_weeks(run):
    run_dir = ROOT / 'outputs' / run
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
    pred = pd.read_parquet(run_dir / 'predictions.parquet')
    if 'tradable' in pred.columns:
        pred = pred[pred.tradable.fillna(False)]
    pred = pred[np.isfinite(pred.score)].copy()
    pred['date'] = pd.to_datetime(pred.date)
    universe = run_dir / 'universe.csv'
    if not universe.exists():
        universe = ROOT / cfg['universe_path']
    pred = pred.merge(pd.read_csv(universe)[['symbol', 'industry_id']], on='symbol', how='left')
    panel = pd.read_parquet(ROOT / cfg['cache_path'],
                            columns=['date', 'symbol', 'close', 'amount', 'observed'])
    panel = panel[panel.observed == 1].copy()
    panel['date'] = pd.to_datetime(panel.date)
    pred = pred.merge(style_panel_cached(panel), on=['date', 'symbol'], how='left')

    weeks = []
    for date, group in pred.groupby('date', sort=True):
        group = group.sort_values(['score', 'symbol'], ascending=[False, True])
        if group.empty or not np.isfinite(group.realized_return).any():
            continue
        weeks.append(dict(date=date, symbols=group.symbol.tolist(),
                          scores=group.score.to_numpy(),
                          logret=group.realized_return.to_numpy(dtype=float),
                          industry=group.industry_id.to_numpy(),
                          frame=group))
    return weeks


_style_cache = {}


def style_panel_cached(panel):
    key = str(panel.date.min()) + str(panel.date.max()) + str(len(panel))
    if key not in _style_cache:
        from quant_mvp.style import style_panel
        _style_cache[key] = style_panel(panel)
    return _style_cache[key]


def transform(variant, week):
    """Transformed score for one week's cross-section, same row order."""
    scores = week['scores']
    if variant == 'raw':
        return scores
    group = week['frame']
    if variant in ('ind_demean', 'ind_z'):
        keyed = group.groupby('industry_id').score
        demeaned = group.score - keyed.transform('mean')
        if variant == 'ind_demean':
            return demeaned.to_numpy()
        return ((demeaned) / (keyed.transform(lambda s: s.std(ddof=0)) + 1e-12)).to_numpy()
    if variant == 'size_resid':
        column = STYLE_COLUMNS.index('log_amount_20w')
        design, _ = design_matrix(group, columns=['log_amount_20w'])
        return scores - fitted_component(scores, design)
    if variant == 'style_resid':
        design, _ = design_matrix(group, columns=STYLE_COLUMNS)
        return scores - fitted_component(scores, design)
    if variant == 'ind_style_resid':
        out = scores.astype(float).copy()
        for _, sub in group.groupby('industry_id'):
            if len(sub) < 12:
                continue  # too thin to fit a stable within-industry projection
            idx = sub.index
            local_scores = group.loc[idx, 'score'].to_numpy()
            design, _ = design_matrix(sub, columns=STYLE_COLUMNS)
            out[group.index.get_indexer(idx)] = local_scores - fitted_component(local_scores, design)
        return out
    raise ValueError(variant)


def fitted_component(scores, design):
    beta = np.linalg.lstsq(design, scores, rcond=None)[0]
    return design @ beta


def backtest(weeks, variant):
    previous, prev_bench = {}, {}
    rows = []
    for week in weeks:
        returns = {}
        for s, lr in zip(week['symbols'], week['logret']):
            r = np.expm1(lr)
            returns[s] = float(r) if np.isfinite(r) else 0.
        values = transform(variant, week)
        order = np.argsort(-values, kind='stable')[:TOP_N]
        picked = [int(i) for i in order]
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
        liq = week['frame']['log_amount_20w'].rank(pct=True).to_numpy()
        head_liq = [liq[i] for i in picked if np.isfinite(liq[i])]
        rows.append(dict(date=week['date'], net=net, bench=bench_net, turnover=turnover,
                         thin_half=float(np.mean([p < .5 for p in head_liq])) if head_liq else np.nan))
    return pd.DataFrame(rows)


def evaluate_run(tag, run):
    weeks = load_weeks(run)
    table, curves = [], {}
    for variant in TRANSFORMS:
        curve = backtest(weeks, variant)
        curves[variant] = curve
        perf = performance(curve.net)
        perf.update(turnover=float(curve.turnover.mean()),
                    excess_bps=float((curve.net - curve.bench).mean() * 1e4))
        raw = curves['raw']
        merged = curve[['date', 'net']].merge(raw[['date', 'net']], on='date', suffixes=('', '_raw'))
        diff = merged.net - merged.net_raw
        perf.update(diff_bps=float(diff.mean() * 1e4), t=tstat(diff), win=float((diff > 0).mean()),
                    thin_half=float(curve.thin_half.mean()))
        table.append(dict(variant=variant, weeks=len(curve), **perf))
    parity = ''
    engine = ROOT / 'outputs' / run / 'long_only_curve.csv'
    if engine.exists():
        ref = pd.read_csv(engine, parse_dates=['date'])
        merged = curves['raw'][['date', 'net']].merge(ref[['date', 'long_net_return']], on='date')
        parity = f'parity max|dnet|={float((merged.net - merged.long_net_return).abs().max()):.2e}'
    tab = pd.DataFrame(table)
    tab.to_csv(OUT / f'{tag}.csv', index=False)
    print(f'\n===== {tag}  ({run})  {len(weeks)} weeks  {parity} =====')
    print(tab[['variant', 'ann', 'sharpe', 'maxdd', 'turnover', 'excess_bps',
               'diff_bps', 't', 'win', 'thin_half']].round(4).to_string(index=False))
    return {variant: curves[variant][['date', 'net']].rename(columns={'net': variant})
            for variant in TRANSFORMS}


def pool_seeds(frames):
    print('\n===== 1893 attn128: seed-average paired diff vs raw =====')
    rows = []
    for variant in TRANSFORMS:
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
        print(f'  {variant:15s} {rows[-1]["bps"]:+6.1f} bps/wk  t={rows[-1]["t"]:+.2f}  '
              f'win={rows[-1]["win"]:.0%}  ({len(avg)}w)')
    pd.DataFrame(rows).to_csv(OUT / '1893_attn128_pooled.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = evaluate_run('580_monopen', RUNS['580_monopen'])
    seed_frames = [frames]
    for tag in ('1893_attn128_s42', '1893_attn128_s43', '1893_attn128_s44'):
        seed_frames.append(evaluate_run(tag, RUNS[tag]))
    pool_seeds(seed_frames[1:])
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
