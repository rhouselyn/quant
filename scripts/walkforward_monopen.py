"""Walk-forward (annual retrain) comparison against the monopen ens3 baseline.

For a prediction year Y the recipe is re-trained from scratch on 2004 .. Y-2,
the whole year Y-1 is the validation fold used to pick the ens3 window
(best +/-1 validation epoch by Top-20 net Sharpe), and that ensemble then
scores year Y.  Every fold keeps the canonical recipe untouched (same 30
features, universe, execution, costs, seed 42); only the split moves.

Baseline arm: ``real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8_ens3``
which trains on 2004-2017, validates 2018-2020 and scores 2021 -> 2026-10-23.

Full pipeline, no manual step in between:

  fold process (fresh interpreter per fold -> clean GPU/CPU memory)
    train   -> outputs/wf<tag>_monopen_yY   (defer_test; epoch scores dumped)
    ens3    -> outputs/wf<tag>_monopen_yY_ens3 (best +/-1, window rule)
    marker  -> outputs/wf<tag>_monopen_yY/wf_fold.json

  orchestrator (this script, no --fold)
    crop each fold's ens3 predictions to [Y-01-01, (Y+1)-01-01)
    long-only Top-20 EW, 10 bps per side, weekly
    chain the yearly curves (each year starts flat -> one full-turnover week,
    the real cost of retraining), compare with the baseline week by week
    write outputs/wf<tag>_monopen/{summary.json,compare.csv,per_year.csv,
                                 walkforward_curve.csv,compare.png}

Resumable: completed folds are skipped; a fold dir without a marker is wiped
and retrained; a stale ensemble dir is rebuilt.  A failed fold is reported and
the remaining folds still run.

Usage:
  python scripts/walkforward_monopen.py                       # 2021..2026, 8 ep
  python scripts/walkforward_monopen.py --years 2026 --epochs 1 --tag smoke
  python scripts/walkforward_monopen.py --analyze-only        # redo the tables
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from quant_mvp.long_only import long_only_backtest, performance  # noqa: E402
from ensemble_best_window import window_for  # noqa: E402

BASE_CONFIG = ROOT / 'configs/hierarchical_580_monopen_baseline.yaml'
# 2026-11-01 基线切换：年度重训配置随 canonical yaml 走（现为 attn d128/4头），
# 冻结参考改为 merge_monopen_attnenc_d128h4_3seed。旧参考
# real_hierarchical_580_path30_2004_train0418_val1821_monopen_ep_e8_ens3 保留，
# 历史 wf_monopen_y2021..2026 账本仍是旧基线产物，跨基线比较需注明。
REFERENCE_RUN = 'merge_monopen_attnenc_d128h4_3seed'
REFERENCE_ENS = ROOT / 'outputs' / REFERENCE_RUN
PERIODS_PER_YEAR = 52
DEFAULT_YEARS = '2021-2026'


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def tstat(x, lag=0):
    """Mean t-stat; ``lag>0`` switches to a Newey-West HAC standard error."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float('nan')
    mean = x.mean()
    d = x - mean
    var = float((d * d).mean())
    if lag:
        if n <= lag + 1:
            return float('nan')
        for k in range(1, lag + 1):
            gamma = float((d[k:] * d[:-k]).mean())
            var += 2.0 * (1.0 - k / (lag + 1.0)) * gamma
    se = np.sqrt(var / n)
    return float(mean / se) if se > 0 else float('nan')


def parse_years(value):
    years = []
    for chunk in str(value).split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if '-' in chunk:
            lo, hi = (int(v) for v in chunk.split('-'))
            years.extend(range(lo, hi + 1))
        else:
            years.append(int(chunk))
    return sorted(set(years))


def load_dates(cfg):
    panel = pd.read_parquet(ROOT / cfg['cache_path'], columns=['date'])
    return np.array(sorted(pd.to_datetime(panel['date'].unique())))


def year_first_index(dates, year):
    """Number of bars strictly before Jan 1 of ``year``."""
    return int(np.searchsorted(dates, np.datetime64(f'{year}-01-01'), side='left'))


def fold_run_name(tag, year):
    return f'wf{tag}_monopen_y{year}'


def training_done(out, epochs):
    metrics = out / 'training_metrics.csv'
    if not (metrics.exists() and (out / 'epoch_scores.parquet').exists()):
        return False
    try:
        return len(pd.read_csv(metrics)) >= epochs
    except Exception:
        return False


def read_curve(path):
    curve = pd.read_csv(path, parse_dates=['date'])
    curve['excess'] = curve.long_net_return - curve.benchmark_net_return
    return curve


def yearly_metrics(curve):
    net = curve.long_net_return.to_numpy(dtype=float)
    perf = performance(net, PERIODS_PER_YEAR)
    excess = net - curve.benchmark_net_return.to_numpy(dtype=float)
    return dict(
        total_return=float(np.prod(1 + net) - 1),
        net_ann=perf['annualized_return'],
        sharpe=perf['sharpe'],
        maxdd=perf['max_drawdown'],
        turnover=float(curve.long_turnover.mean()),
        excess_bps=float(excess.mean() * 1e4),
        excess_t=tstat(excess),
        weeks=int(len(curve)),
    )


# --------------------------------------------------------------------------- #
# one fold: train + ens3 (runs in its own process)
# --------------------------------------------------------------------------- #
def run_fold(year, epochs, seed, tag):
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding='utf-8'))
    dates = load_dates(cfg)
    train_end = year_first_index(dates, year - 1)
    valid_end = year_first_index(dates, year)
    if train_end - cfg['lookback'] < 100:
        raise ValueError(f'{year}: training window too short ({train_end} bars)')
    cfg.update(epochs=epochs, seed=seed, train_end=train_end, valid_end=valid_end)

    run = fold_run_name(tag, year)
    out = ROOT / 'outputs' / run
    marker = out / 'wf_fold.json'
    if marker.exists():
        print(f'[{year}] fold already complete: {out.relative_to(ROOT)}', flush=True)
        return json.loads(marker.read_text(encoding='utf-8'))

    if not training_done(out, epochs):
        if out.exists():
            print(f'[{year}] wiping incomplete run {out.relative_to(ROOT)}', flush=True)
            shutil.rmtree(out)
        print(f'[{year}] train 2004..{dates[train_end - 1].date()} '
              f'({train_end} bars) | valid {dates[train_end].date()}..'
              f'{dates[valid_end - 1].date()} | score from {dates[valid_end].date()} | '
              f'{epochs} epochs', flush=True)
        from quant_mvp.hierarchy_engine import train
        started = time.perf_counter()
        train(cfg, out, defer_test=True)
        print(f'[{year}] training done in {time.perf_counter() - started:.1f}s', flush=True)
    else:
        print(f'[{year}] reusing completed training in {out.relative_to(ROOT)}', flush=True)

    for stale in out.parent.glob(f'{run}_ens*'):
        if stale.is_dir():
            print(f'[{year}] removing stale ensemble dir {stale.name}', flush=True)
            shutil.rmtree(stale)
    result = subprocess.run(
        [sys.executable, 'scripts/ensemble_best_window.py', run, '--rule', 'window'],
        cwd=ROOT)
    ens_dirs = [d for d in out.parent.glob(f'{run}_ens*')
                if d.is_dir() and (d / 'metrics.json').exists()]
    if result.returncode != 0 or not ens_dirs:
        raise RuntimeError(f'{run}: ens3 build failed (returncode {result.returncode})')
    ens_dir = max(ens_dirs, key=lambda d: d.stat().st_mtime)

    training = pd.read_csv(out / 'training_metrics.csv').sort_values('epoch')
    best = int(training.sort_values('val_long_net_sharpe', ascending=False).iloc[0].epoch)
    window = [e for e in window_for(best, int(training.epoch.max()))
              if 1 <= e <= int(training.epoch.max())]
    info = dict(
        year=year, run=run, train_end=train_end, valid_end=valid_end, epochs=epochs,
        seed=seed,
        train_first_date=str(dates[cfg['lookback']].date()),
        train_last_date=str(dates[train_end - 1].date()),
        valid_first_date=str(dates[train_end].date()),
        valid_last_date=str(dates[valid_end - 1].date()),
        best_epoch=best, ens_window=window,
        ens_dir=str(ens_dir.relative_to(ROOT)),
        val_long_net_sharpe=float(training.loc[training.epoch == best,
                                               'val_long_net_sharpe'].iloc[0]),
    )
    marker.write_text(json.dumps(info, indent=2), encoding='utf-8')
    return info


# --------------------------------------------------------------------------- #
# comparison (orchestrator)
# --------------------------------------------------------------------------- #
def analyse(years, tag):
    out_dir = ROOT / 'outputs' / f'wf{tag}_monopen'
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding='utf-8'))
    top_n, cost = cfg['long_top_n'], cfg['transaction_cost_bps']

    base = read_curve(REFERENCE_ENS / 'long_only_curve.csv')
    base_pred = pd.read_parquet(REFERENCE_ENS / 'predictions.parquet')
    base_pred['date'] = pd.to_datetime(base_pred['date'])
    base_ic = base_pred.groupby('date').rank_ic.first().dropna()

    folds, curves, preds, per_year = [], [], [], []
    for year in years:
        fold_out = ROOT / 'outputs' / fold_run_name(tag, year)
        marker = fold_out / 'wf_fold.json'
        if not marker.exists():
            print(f'[{year}] skipped in analysis: no completed fold marker', flush=True)
            continue
        info = json.loads(marker.read_text(encoding='utf-8'))
        folds.append(info)
        pred = pd.read_parquet(ROOT / info['ens_dir'] / 'predictions.parquet')
        pred['date'] = pd.to_datetime(pred['date'])
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        pred = pred[(pred.date >= start) & (pred.date < end)].copy()
        curve, _ = long_only_backtest(pred, top_n, cost, PERIODS_PER_YEAR)
        curve['excess'] = curve.long_net_return - curve.benchmark_net_return
        curves.append(curve)
        preds.append(pred)
        ic = pred.groupby('date').rank_ic.first().dropna()
        base_curve = base[(base.date >= start) & (base.date < end)]
        base_ic_year = base_ic[(base_ic.index >= start) & (base_ic.index < end)]
        paired = curve.merge(base_curve[['date', 'long_net_return', 'excess']],
                             on='date', suffixes=('_wf', '_base'))
        per_year.append(dict(
            year=year, weeks=int(len(curve)),
            best_epoch=info['best_epoch'], ens_window=str(info['ens_window']),
            wf=yearly_metrics(curve), wf_rank_ic=float(ic.mean()),
            base=yearly_metrics(base_curve), base_rank_ic=float(base_ic_year.mean()),
            diff_bps=float((paired.long_net_return_wf
                            - paired.long_net_return_base).mean() * 1e4),
            diff_t=tstat(paired.long_net_return_wf - paired.long_net_return_base),
            diff_t_nw5=tstat(paired.long_net_return_wf - paired.long_net_return_base, lag=5),
            excess_diff_bps=float((paired.excess_wf - paired.excess_base).mean() * 1e4),
            win_rate=float((paired.long_net_return_wf > paired.long_net_return_base).mean()),
            paired_weeks=int(len(paired)),
        ))

    if not curves:
        raise RuntimeError('no completed folds to analyse')

    wf_curve = (pd.concat(curves, ignore_index=True)
                .drop_duplicates('date').sort_values('date').reset_index(drop=True))
    wf_curve['excess'] = wf_curve.long_net_return - wf_curve.benchmark_net_return
    wf_curve['wf_net_equity'] = (1 + wf_curve.long_net_return).cumprod()
    wf_curve['wf_bench_equity'] = (1 + wf_curve.benchmark_net_return).cumprod()
    wf_pred = pd.concat(preds, ignore_index=True)

    wf_overall = yearly_metrics(wf_curve)
    wf_overall['rank_ic'] = float(wf_pred.groupby('date').rank_ic.first().dropna().mean())
    wf_overall['benchmark_ann'] = performance(
        wf_curve.benchmark_net_return.to_numpy(), PERIODS_PER_YEAR)['annualized_return']

    common = wf_curve.merge(base[['date', 'long_net_return', 'excess']], on='date',
                            suffixes=('_wf', '_base'))
    base_common_curve = base[base.date.isin(common.date)]
    base_common = yearly_metrics(base_common_curve)
    base_ic_common = base_ic[base_ic.index.isin(common.date)]
    base_common['rank_ic'] = float(base_ic_common.mean())

    diff = common.long_net_return_wf - common.long_net_return_base
    ex_diff = common.excess_wf - common.excess_base
    paired_overall = dict(
        weeks=int(len(common)),
        diff_bps=float(diff.mean() * 1e4), diff_t=tstat(diff),
        diff_t_nw5=tstat(diff, lag=5),
        win_rate=float((diff > 0).mean()),
        excess_diff_bps=float(ex_diff.mean() * 1e4),
        excess_diff_t=tstat(ex_diff), excess_diff_t_nw5=tstat(ex_diff, lag=5),
        excess_win_rate=float((ex_diff > 0).mean()),
    )

    reference = json.loads((REFERENCE_ENS / 'metrics.json').read_text(encoding='utf-8'))
    documented = dict(
        run=REFERENCE_RUN,
        net_ann=reference['long_only']['net']['annualized_return'],
        sharpe=reference['long_only']['net']['sharpe'],
        maxdd=reference['long_only']['net']['max_drawdown'],
        turnover=reference['long_only']['mean_turnover'],
        rank_ic=reference['rank_ic_mean'],
        excess_bps=reference['long_only']['excess_mean'] * 1e4,
        weeks=int(reference['periods']),
        ensemble=str(reference.get('ensemble', {}).get('window')),
    )

    summary = dict(protocol=dict(
        years=years, prediction_rule='re-train 2004..Y-2, validate Y-1 (ens3 best +/-1 '
        'by val Top-20 net Sharpe), score year Y, repeat',
        execution='W-FRI score, next Monday open buy, following Monday open sell, '
                  'Top-20 equal weight, 10 bps per side',
        note='each fold starts flat, so every year pays one full-turnover week '
             '(the real cost of annual retraining)',
        top_n=top_n, cost_bps=cost, periods_per_year=PERIODS_PER_YEAR),
        folds=folds, per_year=per_year,
        overall=dict(walk_forward=wf_overall, baseline_common_weeks=base_common,
                     paired=paired_overall, baseline_documented=documented))

    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    rows = []
    for row in per_year:
        rows.append(dict(year=row['year'], weeks=row['weeks'], best_epoch=row['best_epoch'],
                         ens_window=row['ens_window'],
                         wf_net_ann=row['wf']['net_ann'], wf_sharpe=row['wf']['sharpe'],
                         wf_maxdd=row['wf']['maxdd'], wf_turnover=row['wf']['turnover'],
                         wf_rank_ic=row['wf_rank_ic'], wf_excess_bps=row['wf']['excess_bps'],
                         base_net_ann=row['base']['net_ann'], base_sharpe=row['base']['sharpe'],
                         base_maxdd=row['base']['maxdd'], base_turnover=row['base']['turnover'],
                         base_rank_ic=row['base_rank_ic'],
                         base_excess_bps=row['base']['excess_bps'],
                         diff_bps=row['diff_bps'], diff_t=row['diff_t'],
                         diff_t_nw5=row['diff_t_nw5'], win_rate=row['win_rate'],
                         paired_weeks=row['paired_weeks']))
    rows.append(dict(year='ALL', weeks=wf_overall['weeks'],
                     wf_net_ann=wf_overall['net_ann'], wf_sharpe=wf_overall['sharpe'],
                     wf_maxdd=wf_overall['maxdd'], wf_turnover=wf_overall['turnover'],
                     wf_rank_ic=wf_overall['rank_ic'], wf_excess_bps=wf_overall['excess_bps'],
                     base_net_ann=base_common['net_ann'], base_sharpe=base_common['sharpe'],
                     base_maxdd=base_common['maxdd'], base_turnover=base_common['turnover'],
                     base_rank_ic=base_common['rank_ic'],
                     base_excess_bps=base_common['excess_bps'],
                     diff_bps=paired_overall['diff_bps'], diff_t=paired_overall['diff_t'],
                     diff_t_nw5=paired_overall['diff_t_nw5'],
                     win_rate=paired_overall['win_rate'],
                     paired_weeks=paired_overall['weeks']))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / 'compare.csv', index=False, encoding='utf-8')
    pd.DataFrame([dict(year=r['year'], **r['wf'], rank_ic=r['wf_rank_ic']) for r in per_year]
                 ).to_csv(out_dir / 'per_year.csv', index=False, encoding='utf-8')

    combined = wf_curve.merge(
        base[['date', 'long_net_return', 'long_net_equity']].rename(
            columns={'long_net_return': 'base_long_net_return',
                     'long_net_equity': 'base_net_equity'}),
        on='date', how='inner')
    combined[['date', 'long_net_return', 'benchmark_net_return', 'excess',
              'wf_net_equity', 'wf_bench_equity',
              'base_long_net_return', 'base_net_equity']].to_csv(
        out_dir / 'walkforward_curve.csv', index=False)

    plot_curves(out_dir, combined, per_year)

    show = table.copy()
    for col in ['wf_net_ann', 'wf_maxdd', 'base_net_ann', 'base_maxdd']:
        show[col] = (show[col] * 100).round(1)
    for col in ['wf_sharpe', 'wf_turnover', 'wf_rank_ic', 'base_sharpe', 'base_turnover',
                'base_rank_ic']:
        show[col] = show[col].round(3)
    for col in ['wf_excess_bps', 'base_excess_bps', 'diff_bps']:
        show[col] = show[col].round(1)
    for col in ['diff_t', 'diff_t_nw5', 'win_rate']:
        show[col] = show[col].round(2)
    print('\n=== walk-forward vs baseline (net, Top-20 EW, 10bps/side) ===', flush=True)
    print(show[['year', 'weeks', 'best_epoch', 'ens_window', 'wf_net_ann', 'wf_sharpe',
                'wf_maxdd', 'wf_rank_ic', 'base_net_ann', 'base_sharpe', 'base_rank_ic',
                'diff_bps', 'diff_t', 'diff_t_nw5', 'win_rate']].to_string(index=False),
          flush=True)
    print(f"\npaired (net weekly): {paired_overall['diff_bps']:+.1f} bps/wk, "
          f"t={paired_overall['diff_t']:+.2f}, NW5 t={paired_overall['diff_t_nw5']:+.2f}, "
          f"win {paired_overall['win_rate']:.0%} over {paired_overall['weeks']} weeks\n"
          f"paired (excess):     {paired_overall['excess_diff_bps']:+.1f} bps/wk, "
          f"t={paired_overall['excess_diff_t']:+.2f}, "
          f"NW5 t={paired_overall['excess_diff_t_nw5']:+.2f}, "
          f"win {paired_overall['excess_win_rate']:.0%}", flush=True)
    print(f'\nartefacts: {out_dir.relative_to(ROOT)}', flush=True)
    return summary


def plot_curves(out_dir, combined, per_year):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[2, 1])
    dates = pd.to_datetime(combined.date)
    axes[0].plot(dates, combined.wf_net_equity / combined.wf_net_equity.iloc[0], lw=1.6,
                 color='#1f77b4', label='walk-forward retrain (ens3 each year)')
    axes[0].plot(dates, combined.base_net_equity / combined.base_net_equity.iloc[0], lw=1.6,
                 color='#d62728',
                 label='baseline monopen ens3 (train 2004-17 / val 18-20)')
    axes[0].plot(dates, combined.wf_bench_equity / combined.wf_bench_equity.iloc[0], lw=1.0,
                 ls='--', color='#7f7f7f', label='investable benchmark')
    axes[0].set_title('Long-only Top-20 net equity (same weeks)', fontsize=11)
    axes[0].set_ylabel('equity (rebased)')
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].grid(alpha=.25)

    years = [str(r['year']) for r in per_year]
    x = np.arange(len(years))
    width = 0.38
    axes[1].bar(x - width / 2, [r['wf']['total_return'] * 100 for r in per_year], width,
                color='#1f77b4', label='walk-forward')
    axes[1].bar(x + width / 2, [r['base']['total_return'] * 100 for r in per_year], width,
                color='#d62728', label='baseline')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(years)
    axes[1].set_ylabel('net return (%)')
    axes[1].axhline(0, color='black', lw=.6)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=.25, axis='y')
    axes[1].set_title('per-year net return', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'compare.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--years', default=DEFAULT_YEARS,
                    help='prediction years, e.g. 2021-2026 or 2024,2025')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tag', default='', help='suffix for scratch runs (e.g. smoke)')
    ap.add_argument('--fold', type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()

    if args.fold is not None:
        run_fold(args.fold, args.epochs, args.seed, args.tag)
        return

    years = parse_years(args.years)
    if not args.analyze_only:
        failed = []
        for year in years:
            marker = ROOT / 'outputs' / fold_run_name(args.tag, year) / 'wf_fold.json'
            if marker.exists():
                print(f'[{year}] fold complete, skipping', flush=True)
                continue
            print(f'\n===== fold {year} =====', flush=True)
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--fold', str(year),
                 '--epochs', str(args.epochs), '--seed', str(args.seed),
                 '--tag', args.tag], cwd=ROOT)
            if proc.returncode != 0:
                failed.append(year)
                print(f'[{year}] FAILED (returncode {proc.returncode})', flush=True)
        if failed:
            print(f'\nfailed folds: {failed}', flush=True)
        years = [y for y in years
                 if (ROOT / 'outputs' / fold_run_name(args.tag, y) / 'wf_fold.json').exists()]
        if not years:
            raise SystemExit('no completed folds - nothing to analyse')

    print(f'\nanalysing folds {years}', flush=True)
    analyse(years, args.tag)


if __name__ == '__main__':
    main()

