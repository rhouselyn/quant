"""Train and compare canonical-only continuous-tail and depth ablations.

The new arms run sequentially on one GPU.  Every arm uses its actual
training history to select the best validation Top-20 net-Sharpe epoch and its
+/-1 window.  Test scores are fused per epoch/date with cross-sectional
z-scores, then evaluated with the default buffered long book, its short mirror,
and a 50/50 long/short book.  Test data never participates in epoch selection.

Usage:
  python scripts/run_tail_depth_ablation.py                 # train + compare
  python scripts/run_tail_depth_ablation.py --analyze-only  # rebuild reports
  python scripts/run_tail_depth_ablation.py --smoke         # real-data canonical smoke
"""
import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from quant_mvp.long_only import (  # noqa: E402
    hold_short_target_backtest, hold_target_backtest, performance)
from ensemble_best_window import build_ens, per_date_rank_ic, pick_epochs  # noqa: E402
from run_monopen_baseline import tstat  # noqa: E402

BASE_CONFIG = ROOT / 'configs/hierarchical_580_monopen_baseline.yaml'
BASE_RUN = 'real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8'
RESULT_DIR = ROOT / 'outputs/tail_depth_ablation'
ARMS = [
    dict(key='canonical', label='canonical 4-layer', run=BASE_RUN,
         config=BASE_CONFIG, train=False),
    dict(key='continuous_tail', label='continuous RankIC+Score',
         run='real_hierarchical_580_monopen_continuous_tail',
         config=ROOT / 'configs/hierarchical_580_monopen_continuous_tail.yaml', train=True),
    dict(key='deep8', label='8-layer',
         run='real_hierarchical_580_monopen_deep8',
         config=ROOT / 'configs/hierarchical_580_monopen_deep8.yaml', train=True),
    dict(key='continuous_tail_deep8', label='continuous RankIC+Score + 8-layer',
         run='real_hierarchical_580_monopen_continuous_tail_deep8',
         config=ROOT / 'configs/hierarchical_580_monopen_continuous_tail_deep8.yaml', train=True),
    dict(key='continuous_tail_deep6', label='continuous RankIC+Score + 6-layer',
         run='real_hierarchical_580_monopen_continuous_tail_deep6',
         config=ROOT / 'configs/hierarchical_580_monopen_continuous_tail_deep6.yaml', train=True),
    dict(key='continuous_tail_deep2', label='continuous RankIC+Score + 2-layer',
         run='real_hierarchical_580_monopen_continuous_tail_deep2',
         config=ROOT / 'configs/hierarchical_580_monopen_continuous_tail_deep2.yaml', train=True),
]


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fuse_epochs(scores, epochs):
    """Fuse score snapshots and retain the entry-open tradability mask."""
    selected = scores[scores.epoch.isin(epochs)].copy()
    missing = sorted(set(epochs) - set(selected.epoch.unique()))
    if missing:
        raise ValueError(f'missing epoch scores: {missing}')
    ens = build_ens(scores, epochs)
    if 'tradable' in selected:
        tradable = selected.groupby(['date', 'symbol'], as_index=False).tradable.first()
        ens = ens.merge(tradable, on=['date', 'symbol'], how='left', validate='one_to_one')
        ens['tradable'] = ens.tradable.fillna(False).astype(bool)
    return ens


def combine_curves(long_curve, short_curve):
    """Combine the long and short books with 50/50 gross exposure."""
    curve = long_curve.merge(short_curve, on='date', how='inner', validate='one_to_one')
    if len(curve) != len(long_curve) or len(curve) != len(short_curve):
        raise ValueError('long and short curve calendars differ')
    for kind in ('gross', 'net'):
        curve[f'combined_{kind}_return'] = .5 * (
            curve[f'long_{kind}_return'] + curve[f'short_{kind}_return'])
        curve[f'combined_{kind}_equity'] = (1 + curve[f'combined_{kind}_return']).cumprod()
    curve['combined_turnover'] = .5 * (curve.long_turnover + curve.short_turnover)
    return curve


def curve_metrics(curve):
    """Flatten gross/net performance, turnover and observed cost drag."""
    row = {}
    for book in ('long', 'short', 'combined'):
        for kind in ('gross', 'net'):
            metrics = performance(curve[f'{book}_{kind}_return'], 52)
            for name in ('annualized_return', 'sharpe', 'max_drawdown',
                         'total_return', 'final_equity'):
                row[f'{book}_{kind}_{name}'] = float(metrics[name])
        row[f'{book}_turnover'] = float(curve[f'{book}_turnover'].mean())
        row[f'{book}_cost_drag_ann'] = (
            row[f'{book}_gross_annualized_return'] - row[f'{book}_net_annualized_return'])
        row[f'{book}_cost_drag_bps_week'] = float((
            curve[f'{book}_gross_return'] - curve[f'{book}_net_return']).mean() * 1e4)
    return row


def train_new_arms():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    completed = []
    for spec in ARMS[1:]:
        cfg = yaml.safe_load(spec['config'].read_text(encoding='utf-8'))
        out = ROOT / 'outputs' / spec['run']
        expected = set(range(1, int(cfg['epochs']) + 1))
        done = False
        if (out / 'training_metrics.csv').exists() and (out / 'epoch_scores.parquet').exists():
            history = pd.read_csv(out / 'training_metrics.csv')
            score_epochs = set(pd.read_parquet(out / 'epoch_scores.parquet', columns=['epoch']).epoch.unique())
            done = expected <= set(history.epoch) and expected <= score_epochs
        if done:
            print(f"[reuse] {spec['key']}: all {len(expected)} epochs present", flush=True)
            completed.append(spec['key'])
            continue
        if out.exists():
            raise FileExistsError(f'incomplete run preserved; explicit cleanup required: {out}')
        save_json(RESULT_DIR / 'progress.json', dict(
            status='training', current=spec['key'], completed=completed, updated_at=now()))
        print(f"[train] {spec['key']}: layers={cfg['n_layers']} epochs={cfg['epochs']} "
              f"continuous={cfg.get('continuous_tail_weighting', False)}", flush=True)
        from quant_mvp.hierarchy_engine import train
        train(cfg, out, defer_test=True)
        completed.append(spec['key'])
        save_json(RESULT_DIR / 'progress.json', dict(
            status='training', current=None, completed=completed, updated_at=now()))


_RESULT_DIR_SENTINEL = object()


def analyse(output_dir=_RESULT_DIR_SENTINEL, canonical_only=False):
    if output_dir is _RESULT_DIR_SENTINEL:
        output_dir = RESULT_DIR
    elif output_dir is not None:
        output_dir = Path(output_dir)
    specs = ARMS[:1] if canonical_only else ARMS
    predictions, selections = {}, []
    reference = None
    for spec in specs:
        run_dir = ROOT / 'outputs' / spec['run']
        training = pd.read_csv(run_dir / 'training_metrics.csv')
        scores = pd.read_parquet(run_dir / 'epoch_scores.parquet')
        available = sorted(set(training.epoch) & set(scores.epoch.unique()))
        max_epoch = spec.get('max_epoch')
        if max_epoch is not None:
            available = [epoch for epoch in available if epoch <= int(max_epoch)]
        training = training[training.epoch.isin(available)].copy()
        scores = scores[scores.epoch.isin(available)].copy()
        if not available:
            raise ValueError(f"{spec['key']} has no complete epoch history/scores")
        best, window = pick_epochs(training, 'window')
        fused = fuse_epochs(scores, window)
        return_diff = 0.0
        if reference is None:
            reference = fused[['date', 'symbol', 'realized_return', 'tradable']].copy()
        else:
            checked = fused[['date', 'symbol', 'realized_return', 'tradable']].merge(
                reference, on=['date', 'symbol'], how='outer', suffixes=('_arm', '_canonical'),
                indicator=True, validate='one_to_one')
            if not checked._merge.eq('both').all():
                raise ValueError(f"{spec['key']} prediction keys differ from canonical")
            returns_match = np.isclose(
                checked.realized_return_arm, checked.realized_return_canonical,
                atol=1e-5, rtol=0., equal_nan=True)
            if not returns_match.all():
                return_diff = float(np.nanmax(np.abs(
                    checked.realized_return_arm - checked.realized_return_canonical)))
                raise ValueError(f"{spec['key']} realized returns differ from canonical: {return_diff}")
            if not (checked.tradable_arm.fillna(False).to_numpy(dtype=bool) ==
                    checked.tradable_canonical.fillna(False).to_numpy(dtype=bool)).all():
                raise ValueError(f"{spec['key']} tradable masks differ from canonical")
            fused = fused.drop(columns=['realized_return', 'tradable', 'rank_ic']).merge(
                reference, on=['date', 'symbol'], how='inner', validate='one_to_one')
            fused['rank_ic'] = fused.date.map(per_date_rank_ic(fused))
        cfg = yaml.safe_load(spec['config'].read_text(encoding='utf-8'))
        selections.append(dict(
            arm=spec['key'], run=spec['run'], actual_epochs=int(max(available)),
            best_epoch=int(best), ensemble_window=[int(e) for e in window],
            val_long_net_sharpe=float(training.loc[training.epoch == best,
                                                   'val_long_net_sharpe'].iloc[0]),
            n_layers=int(cfg['n_layers']), configured_epochs=int(cfg['epochs']),
            selection_max_epoch=int(max_epoch) if max_epoch is not None else None,
            continuous_tail_weighting=bool(cfg.get('continuous_tail_weighting')),
            score_smoothing=bool(cfg.get('score_smoothing')),
            score_middle_weight=float(cfg.get('score_middle_weight',.05)),
            max_abs_return_difference_before_alignment=return_diff))
        predictions[spec['key']] = fused

    valid_dates = []
    for pred in predictions.values():
        valid_dates.append(set(pred.loc[np.isfinite(pred.realized_return), 'date']))
    common_dates = sorted(set.intersection(*valid_dates))
    if not common_dates:
        raise ValueError('no common realized-return dates across arms')
    for key in predictions:
        pred = predictions[key]
        predictions[key] = pred[pred.date.isin(common_dates)].copy()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    curves, summary, yearly = {}, [], []
    for spec in specs:
        key = spec['key']
        pred = predictions[key]
        long_curve, _ = hold_target_backtest(
            pred, target_n=20, top_k=150, cost_bps=10., periods_per_year=52)
        short_curve, _ = hold_short_target_backtest(
            pred, target_n=10, top_k=100, cost_bps=10., periods_per_year=52)
        curve = combine_curves(long_curve, short_curve)
        curve['date'] = pd.to_datetime(curve.date)
        curves[key] = curve
        summary.append(dict(
            arm=key, best_epoch=selections[len(summary)]['best_epoch'],
            ensemble_window=str(selections[len(summary)]['ensemble_window']),
            weeks=len(curve), start=str(curve.date.min().date()), end=str(curve.date.max().date()),
            rank_ic=float(pred.groupby('date').rank_ic.first().mean()),
            **curve_metrics(curve)))
        for year, group in curve.groupby(curve.date.dt.year):
            yearly.append(dict(arm=key, year=int(year), weeks=len(group), **curve_metrics(group)))
        if output_dir is not None:
            pred.to_parquet(output_dir / f'{key}_predictions.parquet', index=False)
            curve.to_csv(output_dir / f'{key}_curve.csv', index=False)

    paired_summary, paired_weekly = [], []
    if not canonical_only:
        base = curves['canonical']
        for spec in specs[1:]:
            key = spec['key']
            joined = curves[key].merge(base, on='date', suffixes=('_arm', '_canonical'),
                                       validate='one_to_one')
            for book in ('long', 'short', 'combined'):
                for kind in ('gross', 'net'):
                    column = f'{book}_{kind}_return'
                    diff = joined[f'{column}_arm'] - joined[f'{column}_canonical']
                    paired_summary.append(dict(
                        arm=key, book=book, kind=kind, weeks=len(diff),
                        mean_difference_bps_week=float(diff.mean() * 1e4),
                        t_stat=tstat(diff), win_rate=float((diff > 0).mean()),
                        arm_mean_bps_week=float(joined[f'{column}_arm'].mean() * 1e4),
                        canonical_mean_bps_week=float(joined[f'{column}_canonical'].mean() * 1e4)))
                    paired_weekly.append(pd.DataFrame(dict(
                        date=joined.date, arm=key, book=book, kind=kind,
                        arm_return=joined[f'{column}_arm'],
                        canonical_return=joined[f'{column}_canonical'], difference=diff)))

    results = dict(
        status='complete', created_at=now(),
        protocol=dict(
            selection='validation Top-20 net Sharpe best epoch +/-1; test not used for selection',
            fusion='cross-sectional z-score per epoch/date, equal-weight average',
            returns='canonical raw realized log returns for every arm',
            long='default buffered 20-stock Top-150 book',
            short='default buffered 10-stock Bottom-100 book',
            combined='50% long + 50% short gross and net returns',
            cost_bps=10, periods_per_year=52,
            common_start=common_dates[0], common_end=common_dates[-1], common_weeks=len(common_dates)),
        selection=selections, summary=summary, yearly=yearly, paired=paired_summary)
    if output_dir is not None:
        pd.DataFrame(summary).to_csv(output_dir / 'summary.csv', index=False)
        pd.DataFrame(yearly).to_csv(output_dir / 'yearly.csv', index=False)
        pd.DataFrame(paired_summary).to_csv(output_dir / 'paired_summary.csv', index=False)
        if paired_weekly:
            pd.concat(paired_weekly, ignore_index=True).to_csv(
                output_dir / 'paired_weekly.csv', index=False)
        save_json(output_dir / 'results.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        result = analyse(output_dir=None, canonical_only=True)
        print(pd.DataFrame(result['summary']).to_string(index=False), flush=True)
        print('REAL-DATA SMOKE OK', flush=True)
        return
    try:
        if not args.analyze_only:
            train_new_arms()
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        save_json(RESULT_DIR / 'progress.json', dict(
            status='comparing', current='backtests', updated_at=now()))
        result = analyse()
        save_json(RESULT_DIR / 'progress.json', dict(
            status='complete', current=None, completed=[s['key'] for s in ARMS[1:]],
            results=str(RESULT_DIR / 'results.json'), updated_at=now()))
        columns = ['arm', 'best_epoch', 'ensemble_window', 'rank_ic',
                   'long_net_annualized_return', 'long_net_sharpe',
                   'combined_net_annualized_return', 'combined_net_sharpe',
                   'combined_net_max_drawdown', 'combined_turnover']
        print(pd.DataFrame(result['summary'])[columns].to_string(index=False), flush=True)
        print(f'TAIL/DEPTH ABLATION COMPLETE: {RESULT_DIR / "results.json"}', flush=True)
    except Exception as error:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        save_json(RESULT_DIR / 'progress.json', dict(
            status='failed', error=str(error), traceback=traceback.format_exc(), updated_at=now()))
        raise


if __name__ == '__main__':
    main()
