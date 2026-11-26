"""Equal-weight snapshot ensemble in score space.

Two rules, both ranked by validation Top-20 net Sharpe (the engine's own
selection rule) so the test section is never used for selection:

  top3   (default) take the top-3 epochs over ALL epochs and average them.
  window the old rule: best epoch and its +/-1 neighbours (best-2..best when
         best is the final epoch).

Each epoch's scores are cross-sectionally z-scored per date before averaging
(ranking only needs the cross-sectional order, and z-scoring removes the
per-epoch score-scale drift).  No model weights are loaded or kept: training
with ``save_epoch_scores: true`` dumps every epoch's test-section scores to
``epoch_scores.parquet`` and the engine still only stores best.pt/newest.pt.

Usage:  python scripts/ensemble_best_window.py <run_name> [--rule top3|window]
Writes  outputs/<run>_ens3_top3/  (top3) or outputs/<run>_ens<window>/ (window)
as a dashboard-discoverable experiment, plus prints the comparison table.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from quant_mvp.engine import backtest
from quant_mvp.hierarchy_engine import write_json
from quant_mvp.long_only import long_only_backtest


def window_for(best: int, n_epochs: int) -> list[int]:
    if best >= n_epochs:
        return list(range(n_epochs - 2, n_epochs + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n_epochs)})


def window_for3(best: int, n_epochs: int) -> list[int]:
    """E1 guard, matching quant_mvp.live_score.epoch_window: when the val
    argmax is the first epoch, [1,2] is extended forward to [1,2,3] so every
    boundary book keeps three members (final epoch keeps the last-three rule)."""
    if best >= n_epochs:
        return list(range(n_epochs - 2, n_epochs + 1))
    if best == 1:
        return list(range(1, min(n_epochs, 3) + 1))
    return sorted({max(best - 1, 1), best, min(best + 1, n_epochs)})


def pick_epochs(training: pd.DataFrame, rule: str) -> tuple[int, list[int]]:
    # Prefer the lag-trimmed selection column written by the engine since
    # 2026-11-10 (ledger §26.12.1); fall back to the full-window column for
    # runs that predate it.
    col = ('val_long_net_sharpe_selection'
           if 'val_long_net_sharpe_selection' in training.columns
           else 'val_long_net_sharpe')
    ranked = training.sort_values(col, ascending=False)
    best = int(ranked.iloc[0].epoch)
    if rule == 'top3':
        return best, sorted(int(e) for e in ranked.head(3).epoch)
    if rule == 'window3':
        return best, window_for3(best, int(training.epoch.max()))
    return best, window_for(best, int(training.epoch.max()))


def build_ens(scores: pd.DataFrame, epochs: list[int]) -> pd.DataFrame:
    selected = scores[scores.epoch.isin(epochs)].copy()
    selected['z'] = selected.groupby(['epoch', 'date']).score.transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-12))
    ens = selected.groupby(['date', 'symbol'], as_index=False).agg(
        score=('z', 'mean'), realized_return=('realized_return', 'first'))
    ens['rank_ic'] = ens['date'].map(per_date_rank_ic(ens))
    return ens[['date', 'symbol', 'score', 'realized_return', 'rank_ic']]


def per_date_rank_ic(pred: pd.DataFrame) -> pd.Series:
    ics = {}
    for date, group in pred.groupby('date'):
        valid = group.dropna(subset=['realized_return'])
        ics[date] = float(valid.score.corr(valid.realized_return, method='spearman')) if len(valid) > 2 else np.nan
    return pd.Series(ics)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run = args[0] if args else 'real_hierarchical_580_fri_path_15ep'
    rule = 'top3'
    if '--rule' in sys.argv:
        rule = sys.argv[sys.argv.index('--rule') + 1]

    out = Path('outputs') / run
    cfg = yaml.safe_load((out / 'config.yaml').read_text())
    training = pd.read_csv(out / 'training_metrics.csv')
    best, window = pick_epochs(training, rule)
    if not (out / 'epoch_scores.parquet').exists():
        raise FileNotFoundError('run was trained without save_epoch_scores: true')

    scores = pd.read_parquet(out / 'epoch_scores.parquet')
    ens_pred = build_ens(scores, window)

    if rule == 'top3':
        ens_dir = Path('outputs') / f'{run}_ens3_top3'
        rule_text = ('top-3 validation epochs by Top-20 net Sharpe over all epochs, '
                     'cross-sectional z-score per epoch per date, equal weight')
    else:
        # Named by rule, not member count: the analysis stack (run_monopen_arm,
        # merge_seed_runs, dashboard, longshort_yearbook) expects the `_ens3`
        # suffix, and boundary windows (best epoch 1 or last) legitimately hold
        # 2 members under `window`. The actual window is recorded in
        # config.yaml/metrics.json.
        ens_dir = Path('outputs') / f'{run}_ens3'
        if rule == 'window3':
            rule_text = ('best val epoch +/-1 (epoch 1 -> [1,2,3]; final epoch -> last three), '
                         'cross-sectional z-score per epoch per date, equal weight')
        else:
            rule_text = ('best val epoch +/-1 (final epoch -> last three), '
                         'cross-sectional z-score per epoch per date, equal weight')
    if ens_dir.exists():
        raise FileExistsError(f'{ens_dir} exists; delete it explicitly to rebuild')
    ens_dir.mkdir()
    shutil.copy2(out / 'training_metrics.csv', ens_dir / 'training_metrics.csv')
    cfg_out = dict(cfg, parent_run=run, ensemble_window=window, ensemble_rule=rule_text)
    (ens_dir / 'config.yaml').write_text(yaml.safe_dump(cfg_out, sort_keys=False), encoding='utf-8')
    ens_pred.to_parquet(ens_dir / 'predictions.parquet', index=False)

    curve, long = long_only_backtest(ens_pred, cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    curve.to_csv(ens_dir / 'long_only_curve.csv', index=False)
    metrics = backtest(ens_pred, cfg_out, ens_dir)
    single_curve, single_long = long_only_backtest(
        scores[scores.epoch == best][['date', 'symbol', 'score', 'realized_return', 'rank_ic']],
        cfg['long_top_n'], cfg['transaction_cost_bps'], 52)
    single_ic = per_date_rank_ic(scores[scores.epoch == best])
    old = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    metrics = {**old, **dict(metrics)}
    metrics.update(long_only=long, status='complete',
        ensemble=dict(window=window, best_epoch=best, rule=rule_text),
        single_best_reference=dict(epoch=best, rank_ic_mean=float(single_ic.mean()),
                                   net_sharpe=single_long['net']['sharpe'],
                                   net_ann=single_long['net']['annualized_return']))
    write_json(ens_dir / 'metrics.json', metrics)

    def row(tag, ic, long_dict):
        net = long_dict['net']
        return dict(arm=tag, rank_ic=round(ic, 4), net_ann=f"{net['annualized_return']:.2%}",
                    net_sharpe=round(net['sharpe'], 3), max_dd=f"{net['max_drawdown']:.2%}",
                    turnover=round(long_dict['mean_turnover'], 3))
    rows = [row(f'single_best(E{best})', float(single_ic.mean()), single_long),
            row(f'ensemble{window}', float(ens_pred.drop_duplicates("date").rank_ic.mean()), long)]
    if rule == 'top3':
        ref_win = window_for(best, int(training.epoch.max()))
        if sorted(ref_win) != sorted(window):
            ref_pred = build_ens(scores, ref_win)
            _, ref_long = long_only_backtest(ref_pred, cfg['long_top_n'],
                                             cfg['transaction_cost_bps'], 52)
            rows.append(row(f'ensemble{ref_win} (reference, not saved)',
                            float(ref_pred.drop_duplicates("date").rank_ic.mean()), ref_long))
    print(pd.DataFrame(rows).to_string(index=False), flush=True)



if __name__ == '__main__':
    main()
