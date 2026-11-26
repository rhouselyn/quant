"""Materialise the 5-seed fused lambda=1 ensemble on the 2014-extended dataset.

Same fusion and artifact schema as build_ensemble_run_2014.py, extended to seeds
42/43/44/45/46. Per week each seed's score is z-scored cross-sectionally and
averaged; each member contributes its own best.pt.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from quant_mvp.engine import backtest, rank_ic  # noqa: E402
from quant_mvp.long_only import long_only_backtest  # noqa: E402

OUT = ROOT / 'outputs' / 'ensemble_lambda1_2014_5seed'
DATA = ROOT / 'data' / 'sw_580_observed_features_2014' / 'weekly.parquet'
SEEDS = {
    's42': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014',
    's43': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s43',
    's44': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s44',
    's45': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s45',
    's46': 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1_2014_s46',
}


def prep(run, fname):
    p = pd.read_parquet(ROOT / 'outputs' / run / fname).dropna(subset=['score']).copy()
    p['date'] = pd.to_datetime(p['date'])
    u = pd.read_parquet(DATA)
    u['date'] = pd.to_datetime(u['date'])
    u = u[u.observed == 1][['date', 'symbol', 'amount']]
    p = p.merge(u, on=['date', 'symbol'], how='left')
    p['r'] = np.expm1(p.realized_return)
    return p


def fused_frame(fname):
    base = None
    for tag, run in SEEDS.items():
        p = prep(run, fname)
        p['z'] = p.groupby('date').score.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        col = p[['date', 'symbol', 'z']].rename(columns={'z': tag})
        base = col if base is None else base.merge(col, on=['date', 'symbol'], how='inner')
    p = prep(SEEDS['s42'], fname)[['date', 'symbol', 'realized_return']]
    p = p.merge(base, on=['date', 'symbol'], how='inner')
    p['score'] = p[list(SEEDS)].mean(axis=1)
    p['rank'] = p.groupby('date').score.rank(ascending=False, method='first')
    ics = {}
    for d, g in p.groupby('date'):
        v = g['realized_return'].notna().values
        ics[d] = float(rank_ic(g['score'].values[v], g['realized_return'].values[v])) if v.sum() > 2 else np.nan
    p['rank_ic'] = p['date'].map(ics)
    f = p[['date', 'symbol', 'score', 'realized_return', 'rank_ic']].copy()
    f['date'] = f['date'].astype(str)
    return f


def mean_training():
    hists = [pd.read_csv(ROOT / 'outputs' / run / 'training_metrics.csv') for run in SEEDS.values()]
    merged = hists[0][['epoch']].copy()
    for c in hists[0].columns:
        if c == 'epoch':
            continue
        merged[c] = pd.concat([h.set_index('epoch')[c] for h in hists], axis=1).mean(axis=1).values
    return merged


def member_selection():
    rows = {}
    for tag, run in SEEDS.items():
        h = pd.read_csv(ROOT / 'outputs' / run / 'training_metrics.csv')
        i = h['val_long_net_sharpe'].idxmax()
        rows[tag] = dict(best_epoch=int(h.loc[i, 'epoch']),
                         selection_value=float(h.loc[i, 'val_long_net_sharpe']))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred = fused_frame('predictions.parquet')
    cfg = {'transaction_cost_bps': 10, 'frequency': 'weekly', 'quality_groups': 10}
    metrics = backtest(pred, cfg, OUT)
    curve, lmet = long_only_backtest(pred, 20, 10.0, 52)
    curve.to_csv(OUT / 'long_only_curve.csv', index=False)
    metrics['long_only'] = lmet
    mean_training().to_csv(OUT / 'training_metrics.csv', index=False)
    sel = member_selection()
    metrics.update(
        selection_metric='long_net_sharpe',
        best_epoch=' · '.join(f"{t}:{s['best_epoch']}" for t, s in sel.items()),
        selection_value=float(np.mean([s['selection_value'] for s in sel.values()])),
        backend='torch_mamba2 (5-seed z-score ensemble)',
        device='cuda',
        objective='ensemble_mean_zscore_of_five_lambda1_frozen_gate_seeds_2014',
        ensemble={
            'fusion': 'per-week cross-sectional z-score mean of member scores',
            'members': {t: dict(run=run, **s) for (t, run), s in
                        zip(SEEDS.items(), (sel[t] for t in SEEDS))},
            'note': '2014 扩展数据集 (663周, 60/20/20)。五个种子 42/43/44/45/46，各自 best.pt。',
        })
    for key in ('rankic_tail_fraction', 'rankic_tail_mix'):
        metrics.setdefault(key, None)
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    for fname in ('universe.csv', 'manifest.json', 'config.yaml'):
        src = ROOT / 'outputs' / SEEDS['s42'] / fname
        if src.exists():
            shutil.copy2(src, OUT / fname)
    print('wrote', OUT)
    print('long_only net:', json.dumps(lmet['net'], indent=1))
    print('excess_mean bps/wk', round(1e4 * lmet['excess_mean'], 2),
          'turnover', round(lmet['mean_turnover'], 3), 'periods', lmet['periods'])


if __name__ == '__main__':
    main()
