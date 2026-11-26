"""Paper-trading replay of the clean post-selection weeks (no GPU, no new scoring).

For every week after the epoch-selection cutoff (2026-08-28) the two deployed
vintages are scored exactly as live does (per-run best+/-1 z-average, then
0.5/0.5 across vintages) and the baseline book (buffered long + skipfill short)
is marked to the following week.  This is a retrospective replay, not a live
log: weights and features are causal, and the weeks were never used for
training or epoch selection, so it is a fair pseudo-out-of-sample segment.

Usage: python3 scripts/build_paper_track.py [--start 2026-09-03] [--out outputs/paper_track]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.long_only import (hold_target_backtest, long_only_backtest,
                                 performance, prepare_groups)
from skipfill_short import skipfill_short_curve

ARMS = {
    'abl2000_base_r2023': dict(base='abl2000_base_r2023', weight=0.5),
    'abl2000_base_r2021': dict(base='abl2000_base_r2021', weight=0.5),
}
SEEDS = (42, 43, 44, 45, 46)
CACHE = ROOT / 'data' / 'sw_580_observed_features_2000_fri_path30' / 'weekly.parquet'
COST = 10.


def z(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)


def window_for(run_dir, cfg):
    sel = run_dir / 'live_selection.json'
    if sel.exists():
        d = json.loads(sel.read_text(encoding='utf-8'))
        return list(d['window'])
    m = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
    best = int(m['best_epoch'])
    n = int(cfg.get('epochs', 8))
    if best >= n:
        return list(range(n - 2, n + 1))
    if best == 1:
        return list(range(1, min(n, 3) + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n)})


def run_scores(run):
    rd = ROOT / 'outputs' / run
    cfg = __import__('yaml').safe_load((rd / 'config.yaml').read_text(encoding='utf-8'))
    win = window_for(rd, cfg)
    e = pd.read_parquet(rd / 'epoch_scores.parquet')
    e['date'] = pd.to_datetime(e['date'])
    parts = []
    for ep in win:
        p = e[e.epoch == ep][['date', 'symbol', 'score', 'realized_return']].copy()
        p['score'] = p.groupby('date').score.transform(z)
        parts.append(p)
    ref = parts[0][['date', 'symbol', 'realized_return']]
    m = parts[0][['date', 'symbol', 'score']]
    for p in parts[1:]:
        m = m.merge(p[['date', 'symbol', 'score']].rename(columns={'score': 's2'}),
                    on=['date', 'symbol'])
        m['score'] = (m.score + m.s2) / 2
        m = m.drop(columns='s2')
    m = m.merge(ref, on=['date', 'symbol'], how='left')
    m['score'] = m.groupby('date').score.transform(z)
    return m[['date', 'symbol', 'score', 'realized_return']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2026-09-03', help='first scored bar (inclusive)')
    ap.add_argument('--out', default='outputs/paper_track')
    a = ap.parse_args()
    start = pd.Timestamp(a.start)

    arm_frames = {}
    for arm in ARMS:
        frames = []
        for s in SEEDS:
            run = arm if s == 42 else f'{arm}_s{s}'
            if not (ROOT / 'outputs' / run / 'epoch_scores.parquet').exists():
                print('skip missing', run)
                continue
            p = run_scores(run)
            p = p[p.date >= start]
            p['score'] = p.groupby('date').score.transform(z)
            frames.append(p)
        if not frames:
            raise SystemExit(f'{arm}: no scores')
        ref = frames[0][['date', 'symbol', 'realized_return']]
        m = frames[0][['date', 'symbol', 'score']]
        for p in frames[1:]:
            m = m.merge(p[['date', 'symbol', 'score']].rename(columns={'score': 's2'}),
                        on=['date', 'symbol'])
            m['score'] = (m.score + m.s2) / 2
            m = m.drop(columns='s2')
        m = m.merge(ref, on=['date', 'symbol'], how='left')
        arm_frames[arm] = m
        print(arm, 'weeks', m.date.nunique(), m.date.min().date(), m.date.max().date())

    (a1, p1), (a2, p2) = list(arm_frames.items())
    f = p1[['date', 'symbol', 'score', 'realized_return']].merge(
        p2[['date', 'symbol', 'score']].rename(columns={'score': 's2'}),
        on=['date', 'symbol'])
    f['score'] = 0.5 * f.score + 0.5 * f.s2
    pred = f[['date', 'symbol', 'score', 'realized_return']]

    g = prepare_groups(pred)
    rc, rm = long_only_backtest(pred, 20, COST, 52, groups=g)
    lc, lm = hold_target_backtest(pred, 20, 100, COST, 52, groups=g)

    weekly = pd.read_parquet(CACHE, columns=['date', 'symbol', 'amount'])
    weekly['date'] = pd.to_datetime(weekly['date'])
    m = pred.merge(weekly, on=['date', 'symbol'], how='left').dropna(subset=['amount'])
    m['q'] = np.ceil(m.groupby('date').amount.rank(pct=True) * 5).clip(1, 5).astype(int)
    m['code'] = m.symbol.str.split('.').str[0]
    el = {}
    for fp in (ROOT / 'data' / 'margin_eligibility').glob('*Q*.json'):
        el[fp.stem] = set(json.loads(fp.read_text(encoding='utf-8'))['rz'])
    m['elig'] = [c in el.get(str(pd.Timestamp(d).to_period('Q')), set())
                 for c, d in zip(m.code, m.date)]
    sh, sm = skipfill_short_curve(m, hold_k=30, target_n=10, cost_bps=COST)
    sh = sh.reindex(pd.to_datetime(rc.date)).fillna(0.)

    df = pd.DataFrame(dict(date=pd.to_datetime(rc.date),
                           rebal=rc.long_net_return.to_numpy(),
                           bench=rc.benchmark_net_return.to_numpy(),
                           long_buf100=lc.long_net_return.to_numpy(),
                           short_sf=sh.to_numpy()))
    df['ls_deploy'] = (df.long_buf100 + df.short_sf) / 2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'paper_curve.csv', index=False, encoding='utf-8')
    pred.to_parquet(out / 'paper_predictions.parquet', index=False)

    def stat(x):
        p = performance(np.asarray(x, dtype=float), 52)
        return dict(total=(np.prod(1 + np.asarray(x)) - 1) * 100,
                    ann=p['annualized_return'] * 100, sharpe=p['sharpe'],
                    mdd=p['max_drawdown'] * 100)
    rows = [dict(策略=k, **stat(df[k])) for k in ('rebal', 'long_buf100', 'short_sf', 'ls_deploy')]
    t = pd.DataFrame(rows)
    print(f'\n虚拟盘 {df.date.min().date()} .. {df.date.max().date()}（{len(df)} 周，净 10bps）')
    print(t.round(2).to_string(index=False))
    t.to_csv(out / 'paper_summary.csv', index=False, encoding='utf-8')
    print('\n逐周 ls_deploy:')
    print(' '.join(f'{r.date.strftime("%m-%d")}:{r.ls_deploy*100:+.2f}%' for r in df.itertuples()))


if __name__ == '__main__':
    main()
