"""Materialise the 3-seed fused lambda=1 ensemble as a dashboard-ready run.

Writes outputs/ensemble_lambda1_s42_s43_s44/ with the exact artifact schema the
existing dashboard reads (metrics.json, predictions.parquet, equity_curve.csv,
long_only_curve.csv, training_metrics.csv, universe.csv, manifest.json) by
reusing the engine's own backtest() and long_only_backtest() on the fused
scores. No training happens here.

Fusion: per week, each seed's score is z-scored cross-sectionally (required:
s44's raw score sd is ~25% narrower) and the fused score is the mean of the
three z-scores. Each member contributes its own selected best.pt (s42 ep8,
s43 ep6, s44 ep4). The training panel shows the per-epoch MEAN of the three
members' training_metrics.csv; members' own selection info goes into
metrics.json instead of a fake single best epoch.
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
from longonly_topn_ensemble import SEEDS  # noqa: E402

OUT = ROOT / 'outputs' / 'ensemble_lambda1_s42_s43_s44'
BASE = ROOT / 'outputs' / 'real_hierarchical_580_h5_15ep_gatefrozen0_lambda1'
TAGS = {tag: f'seed {tag}' for tag in SEEDS}


def fused_panel(fname):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from longonly_topn_ensemble import fused_frame
    f = fused_frame(fname)
    f['date'] = f['date'].astype(str)
    ics = {}
    for d, g in f.groupby('date'):
        v = g['realized_return'].notna().values
        ics[d] = float(rank_ic(g['score'].values[v], g['realized_return'].values[v])) if v.sum() > 2 else np.nan
    f['rank_ic'] = f['date'].map(ics)
    return f[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]


def mean_training():
    hists = [pd.read_csv(ROOT / 'outputs' / run / 'training_metrics.csv') for run in SEEDS.values()]
    merged = hists[0][['epoch']].copy()
    for c in hists[0].columns:
        if c == 'epoch':
            continue
        vals = pd.concat([h.set_index('epoch')[c] for h in hists], axis=1)
        merged[c] = vals.mean(axis=1).values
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
    pred = fused_panel('predictions.parquet')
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
        backend='torch_mamba2 (3-seed z-score ensemble)',
        device='cuda',
        objective='ensemble_mean_zscore_of_three_lambda1_frozen_gate_seeds',
        ensemble={
            'fusion': 'per-week cross-sectional z-score mean of member scores',
            'members': {t: dict(run=run, **s) for (t, run), s in
                        zip(SEEDS.items(), (sel[t] for t in SEEDS))},
            'note': '每个成员用自己的 best.pt；无二次选模。训练面板为三个成员逐轮均值。',
        })
    for key in ('rankic_tail_fraction', 'rankic_tail_mix'):
        metrics.setdefault(key, None)
    (OUT / 'metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    for fname in ('universe.csv', 'manifest.json', 'config.yaml'):
        src = BASE / fname
        if src.exists():
            shutil.copy2(src, OUT / fname)
    print('wrote', OUT)
    print('long_only:', json.dumps(lmet['net'], indent=1)[:300])


if __name__ == '__main__':
    main()
