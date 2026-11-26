"""Long-book liquidity allocation sweep (zero training).

Each allocation is a vector of per-quintile counts (q1=thinnest .. q5=most
liquid) summing to 20.  Per week: pick top-k by score inside each bucket,
fill any shortfall from the global best-ranked names not yet picked, then run
the official ``long_only_backtest`` (Monday-open, tradable filter, 10bps).

Also reports each allocation combined 50/50 with the skip-and-fill margin
short book (hold_k=30) so the long choice can be read in the context of the
full stack.  Select on the validation window; read the test window once.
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
sys.path.insert(0, str(ROOT / 'scripts'))
from quant_mvp.long_only import long_only_backtest, performance  # noqa: E402
from skipfill_short import (load_predictions_with_liquidity,  # noqa: E402
                            skipfill_short_curve)



DATA = ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet'
ALLOCS = {
    'global':      None,
    'thin20':      [20, 0, 0, 0, 0],
    'bell18_2':    [18, 0, 0, 0, 2],
    'bell16_4':    [16, 0, 0, 0, 4],
    'bell15_5':    [15, 0, 0, 0, 5],
    'bell14_6':    [14, 0, 0, 0, 6],
    'bell12_8':    [12, 0, 0, 0, 8],
    'bell10_10':   [10, 0, 0, 0, 10],
    'tilt10_532':  [10, 5, 3, 2, 0],
    'smooth8642':  [8, 6, 4, 2, 0],
    'equal':       [4, 4, 4, 4, 4],
    'liq_tilt':    [2, 3, 4, 5, 6],
    'liquid20':    [0, 0, 0, 0, 20],
}


def tstat(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def select_keys(m, alloc):
    keys = set()
    for d, g in m.groupby('date'):
        picked = []
        if alloc is None:
            picked.append(g.nlargest(20, 'score'))
        else:
            chosen = []
            for q, k in enumerate(alloc, start=1):
                if k <= 0:
                    continue
                b = g[g.q == q].dropna(subset=['score'])
                chosen.append(b.nlargest(min(k, len(b)), 'score'))
            sel = pd.concat(chosen) if chosen else pd.DataFrame()
            short = 20 - len(sel)
            if short > 0:
                rest = g.drop(sel.index, errors='ignore').nlargest(short, 'score')
                sel = pd.concat([sel, rest])
            picked.append(sel.head(20))
        sel = picked[0]
        keys.update(zip(sel.date, sel.symbol))
    return keys


def run_alloc(m, alloc, execution):
    keys = select_keys(m, alloc)
    mm = m.copy()
    mm['keep'] = [(d, s) in keys for d, s in zip(mm.date, mm.symbol)]
    # Full cross-section with boosted scores so the backtest's Top-20 equals the
    # allocation while its equal-weight benchmark stays the full universe.
    pred = mm[['date', 'symbol', 'score', 'realized_return']].copy()
    pred['score'] = np.where(mm['keep'], 1e6 + mm['score'], -1e6 + mm['score'])
    if 'tradable' in mm.columns:
        pred['tradable'] = mm['tradable'].fillna(False).astype(bool)
    curve, met = long_only_backtest(pred, 20, 10.0, 52, execution=execution)
    curve = curve.set_index('date')
    # matched benchmark: head's own amount-decile mix, universe = full cross-section
    matched_rows = []
    for d, g_all in mm.groupby('date'):
        sel = g_all[g_all['keep']].nlargest(20, 'score')
        if len(sel) < 20:
            continue
        mix = sel.dec.value_counts(normalize=True).reindex(range(1, 11)).fillna(0)
        bmean = g_all.groupby('dec').realized_return.mean().reindex(range(1, 11))
        if bmean.notna().all():
            matched_rows.append(dict(date=d, matched=float((bmean * mix).sum()),
                                     head=sel.realized_return.mean(),
                                     apct=float(sel.apct.mean())))
    mt = pd.DataFrame(matched_rows).set_index('date')
    mt = mt.reindex(curve.index).dropna()
    net_ret = (1 - curve.loc[mt.index, 'long_turnover'] * 10 / 1e4) * (1 + mt['head']) - 1
    matched_exc = (net_ret - mt['matched']).astype(float)
    raw_exc = (curve.long_net_return - curve.benchmark_net_return).astype(float)
    p = performance(curve.long_net_return)
    return dict(
        ann=round(p['annualized_return'], 4), sharpe=round(p['sharpe'], 3),
        mdd=round(p['max_drawdown'], 4), turnover=round(float(curve.long_turnover.mean()), 3),
        raw_bps=round(float(raw_exc.mean() * 1e4), 1), raw_t=round(tstat(raw_exc), 2),
        matched_bps=round(float(matched_exc.mean() * 1e4), 1),
        matched_t=round(tstat(matched_exc), 2),
        head_apct=round(float(mt.apct.mean()), 3), weeks=int(len(curve)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-run', default='abl2000_base_3seed_val')
    ap.add_argument('--test-run', default='merge_abl2000_base_3seed')
    ap.add_argument('--short-hold-k', type=int, default=30)
    args = ap.parse_args()
    out = {}
    for tag, run in [('val', args.val_run), ('test', args.test_run)]:
        m = load_predictions_with_liquidity(run)
        m['dec'] = np.ceil(m.apct * 10).clip(1, 10).astype(int)
        cfg_p = ROOT / 'outputs' / run / 'config.yaml'
        execution = (yaml.safe_load(cfg_p.read_text(encoding='utf-8')).get('execution')
                     if cfg_p.exists() else None)
        short_r, _ = skipfill_short_curve(m, hold_k=args.short_hold_k)
        rows = []
        for name, alloc in ALLOCS.items():
            r = run_alloc(m, alloc, execution)
            pred_keys = select_keys(m, alloc)
            mm = m.copy()
            mm['keep'] = [(d, s) in pred_keys for d, s in zip(mm.date, mm.symbol)]
            pred = mm[['date', 'symbol', 'score', 'realized_return']].copy()
            pred['score'] = np.where(mm['keep'], 1e6 + mm['score'], -1e6 + mm['score'])
            if 'tradable' in mm.columns:
                pred['tradable'] = mm['tradable'].fillna(False).astype(bool)
            curve, _ = long_only_backtest(pred, 20, 10.0, 52, execution=execution)
            curve = curve.set_index('date')
            j = pd.concat([curve.long_net_return.rename('L'), short_r.rename('S')],
                          axis=1).dropna()
            pc = performance((j.L + j.S) / 2)
            r.update(alloc=name, weights=str(alloc),
                     combo_sharpe=round(pc['sharpe'], 3),
                     combo_ann=round(pc['annualized_return'], 4))
            rows.append(r)
        tbl = pd.DataFrame(rows)
        print(f'\n=== {tag}: {run} ===')
        cols = ['alloc', 'ann', 'sharpe', 'mdd', 'turnover', 'raw_bps', 'raw_t',
                'matched_bps', 'matched_t', 'head_apct', 'combo_sharpe', 'combo_ann']
        print(tbl[cols].sort_values('sharpe', ascending=False).to_string(index=False))
        out[tag] = rows
    (ROOT / 'outputs/long_alloc_sweep.json').write_text(json.dumps(out, indent=1),
                                                        encoding='utf-8')
    print('\nwrote outputs/long_alloc_sweep.json')


if __name__ == '__main__':
    main()
