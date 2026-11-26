"""Test separate CS epoch selection and frozen BCE allocation on v3 baskets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_weekly_architecture import (
    BOOKS, DEV_CUT, attach_short_eligibility, build_proxy_panel, evaluation_dates,
    fuse_epochs, fuse_seeds, read_short_snapshots, replay, replay_dates,
)
from followup_replay_baselines import ROOT, RUNS, SESSIONS, WINDOWS, scores
from r1111_common import paired_stats, perf_summary, write_json

OUT = ROOT / 'outputs/weekly_followup_v1/eval/combo_controls_v1'
BCE = ROOT / 'outputs/directional_2018/three_seed/followup/context_ablation_full_val'
BOOK = BOOKS['LS50']
CASH = (20, 0, .5, 0.)
COSTS = ((10, .08), (30, .08), (30, .12))


def proxy_and_days(directory, sessions, cutoff):
    panel = pd.read_parquet(directory / 'weekly.parquet', columns=['date', 'symbol', 'open', 'close', 'amount', 'observed'])
    panel['date'] = pd.to_datetime(panel.date)
    proxy = attach_short_eligibility(build_proxy_panel(panel, session_data=sessions), read_short_snapshots(cutoff))
    days = replay_dates(evaluation_dates(directory))
    market_open = pd.to_datetime(sessions.groupby('week').market_date.first())
    proxy['exit_at'] = proxy.exit_week.map(market_open)
    return proxy, days


def route(proxy, long, short):
    long = long.rename(columns={'score': 'score_long'})
    short = short.rename(columns={'score': 'score_short'})
    key = ['date', 'symbol']
    result = proxy.merge(long, on=key, how='left', validate='one_to_one').merge(
        short, on=key, how='left', validate='one_to_one')
    if not np.array_equal(np.isfinite(result.score_long), np.isfinite(result.score_short)):
        raise ValueError('inconsistent long and short score coverage')
    return result


def stats(a, b, days):
    assert a.date.tolist() == b.date.tolist() == days.tolist()
    return dict(candidate=perf_summary(a.net), control=perf_summary(b.net),
                paired=paired_stats(a.net, b.net, dates=days),
                turnover=float(a.turnover.mean()), control_turnover=float(b.turnover.mean()))


def both_markets(proxy, days):
    covered = [set(proxy.loc[proxy.symbol.str.endswith(suffix) & proxy.short_snapshot.notna(), 'date'])
               for suffix in ('.SS', '.SZ')]
    return days[days.isin(covered[0] & covered[1])]


def compare_short_routes(candidate, control, days):
    comparisons, weekly = {}, []
    for cost, borrow in COSTS:
        a, _ = replay(candidate, days, BOOK, cost_bps=cost, borrow_ann=borrow)
        b, _ = replay(control, days, BOOK, cost_bps=cost, borrow_ann=borrow)
        cash, _ = replay(control, days, CASH, cost_bps=cost, borrow_ann=borrow)
        comparisons[f'{cost}/{borrow:.2f}'] = dict(vs_fixed=stats(a, b, days),
            vs_cash=stats(a, cash, days), fixed_vs_cash=stats(b, cash, days))
        weekly.append(a.assign(fixed_net=b.net, cash_net=cash.net, cost=cost, borrow=borrow))
    return comparisons, pd.concat(weekly, ignore_index=True)


def select_short_epochs(proxy, days):
    first_2020 = days[days.year == 2020][0]
    sz = proxy.symbol.str.endswith('.SZ')
    covered = proxy.loc[sz & proxy.short_snapshot.notna() & proxy.exit_at.lt(first_2020), 'date'].unique()
    fit_days = days[(days.year < 2020) & days.isin(covered)]
    fit = proxy[proxy.date.isin(fit_days)].copy()
    fit['short_ok'] &= fit.symbol.str.endswith('.SZ')
    windows, details, selected, fixed, longs = {}, {}, [], [], []
    for seed, old in WINDOWS.items():
        long, short = [pd.read_parquet(RUNS / 'runs' / f'{arm}_s{seed}' / 'dev_scores.parquet')
                       for arm in ('B0', 'CS')]
        long['date'] = pd.to_datetime(long.date)
        short['date'] = pd.to_datetime(short.date)
        long = fuse_epochs(long, old)
        longs.append(long)
        cash, _ = replay(route(fit, long, long), fit_days, CASH)
        trials, fused = {}, {}
        for start in range(1, 7):
            win = tuple(range(start, start + 3))
            fused[win] = fuse_epochs(short, win)
            combo, _ = replay(route(fit, long, fused[win]), fit_days, BOOK)
            inc = combo.net - cash.net
            trials[win] = dict(**perf_summary(inc), bps=float(inc.mean() * 1e4))
        best = max(trials, key=lambda win: (trials[win]['sharpe'], win == tuple(old)))
        windows[seed] = list(best)
        details[seed] = {'-'.join(map(str, win)): row for win, row in trials.items()}
        selected.append(fused[best])
        fixed.append(fused[tuple(old)])
    check_days = both_markets(proxy, days[days.year == 2020])
    check = proxy[proxy.date.isin(check_days)]
    long = fuse_seeds(longs)
    control = route(check, long, fuse_seeds(fixed))
    candidate = route(check, long, fuse_seeds(selected))
    comparisons, _ = compare_short_routes(candidate, control, check_days)
    return dict(fit_weeks=len(fit_days), last_fit_week=str(fit_days[-1].date()),
                first_check_week=str(check_days[0].date()), check_weeks=len(check_days),
                selected=windows, fixed=WINDOWS, trials=details, comparisons=comparisons)


def history_short_selection(out, proxy, days):
    metrics_path = out / 'short_selection_history.json'
    weekly_path = out / 'short_selection_history.parquet'
    if metrics_path.exists() or weekly_path.exists():
        raise FileExistsError('historical short selection output already exists')
    declared = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))['short_selection']['selected']
    members = []
    for seed, fixed in WINDOWS.items():
        epochs = declared[str(seed)]
        export = RUNS / 'eval' / f'history_CS_s{seed}' if epochs == fixed else out / 'history_scores' / f'CS_s{seed}'
        frame = pd.read_parquet(export / 'history_scores.parquet')
        frame['date'] = pd.to_datetime(frame.date)
        members.append(fuse_epochs(frame, epochs))
    days = both_markets(proxy, days)
    source = proxy[proxy.date.isin(days)]
    long = scores('history', 'B0')
    control = route(source, long, scores('history', 'CS'))
    candidate = route(source, long, fuse_seeds(members))
    result, weekly = compare_short_routes(candidate, control, days)
    weekly.to_parquet(weekly_path, index=False)
    write_json(metrics_path, dict(selected=declared, comparisons=result))
    print('historical short selection done', len(days), 'weeks', flush=True)


def compare_allocations(proxy, days, phase, fallback=False):
    joint = pd.read_csv(BCE / 'portfolio_weekly.csv', parse_dates=['date'])
    frozen = pd.read_csv(BCE / 'projection_freeze_sweep/weekly.csv', parse_dates=['date'])
    split = 'val' if phase == 'validation' else 'test'
    signals = dict(joint=joint.query('arm == "mean_bce" and split == @split').set_index('date').score,
                   freeze10=frozen.query('arm == "freeze_10" and split == @split').set_index('date').score)
    days = both_markets(proxy, days)
    common = days.isin(signals['joint'].index) & days.isin(signals['freeze10'].index)
    if not fallback:
        days = days[common]
    source = route(proxy[proxy.date.isin(days)], scores(phase, 'B0'), scores(phase, 'CS'))
    allocation = {f'static_{int(100 * w)}': pd.Series(w, index=days) for w in (.4, .5, .55, .6, .7)}
    for name, signal in signals.items():
        logit = signal.reindex(days)
        for low, high in ((.4, .7), (.45, .55)):
            weights = pd.Series(np.where(logit.gt(0), high, low), index=days).where(logit.notna(), .5)
            allocation[f'{name}_{round(low * 100)}_{round(high * 100)}'] = weights
    # A same-period exposure control isolates variation in weights for attribution.
    # The full-period average is a descriptive comparator chosen after replay.
    result, weekly = {}, []
    for cost, borrow in COSTS:
        ref, _ = replay(source, days, BOOK, cost_bps=cost, borrow_ann=borrow)
        same_weights, _ = replay(source, days, BOOK, cost_bps=cost, borrow_ann=borrow,
                                 long_share_by_date=allocation['static_50'])
        pd.testing.assert_frame_equal(ref, same_weights, check_exact=True)
        result[f'{cost}/{borrow:.2f}'] = reports = {}
        for name, weights in allocation.items():
            run, _ = replay(source, days, BOOK, cost_bps=cost, borrow_ann=borrow, long_share_by_date=weights)
            mean = float(weights.mean())
            row = dict(mean_target_long=mean, **stats(run, ref, days))
            if not name.startswith('static_'):
                static, _ = replay(source, days, BOOK, cost_bps=cost, borrow_ann=borrow,
                                   long_share_by_date=pd.Series(mean, index=days))
                row['vs_matched_exposure'] = stats(run, static, days)
            reports[name] = row
            weekly.append(run.assign(phase=phase, arm=name, cost=cost, borrow=borrow,
                                     target_long=weights.to_numpy(), ref_net=ref.net))
    return result, pd.concat(weekly, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    addendum = parser.add_mutually_exclusive_group()
    addendum.add_argument('--history-short', action='store_true')
    addendum.add_argument('--history-allocation', action='store_true')
    args = parser.parse_args()
    if not (args.history_short or args.history_allocation) and args.out.exists():
        raise FileExistsError(args.out)
    sessions = pd.read_parquet(SESSIONS)
    if args.history_short or args.history_allocation:
        full, days = proxy_and_days(ROOT / 'data/sw_580_observed_features_2000_fri_path30', sessions,
                                    pd.Timestamp('2026-10-24'))
        days = days[days >= pd.Timestamp('2021-01-08')]
        if args.history_short:
            history_short_selection(args.out, full, days)
        else:
            metrics = args.out / 'allocation_history_full.json'
            weekly = args.out / 'allocation_history_full.parquet'
            if metrics.exists() or weekly.exists():
                raise FileExistsError('full-history allocation output already exists')
            result, rows = compare_allocations(full, days, 'history', fallback=True)
            args.out.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(weekly, index=False)
            write_json(metrics, result)
            print('full-history allocation done', flush=True)
        return
    dev, days = proxy_and_days(RUNS / 'dev_data', sessions, DEV_CUT)
    selection = select_short_epochs(dev, days)
    print('short windows:', selection['selected'], 'on', selection['fit_weeks'], 'weeks', flush=True)
    validation, val_rows = compare_allocations(dev, days[days.year == 2020], 'validation')
    print('allocation validation done', flush=True)
    full, days = proxy_and_days(ROOT / 'data/sw_580_observed_features_2000_fri_path30', sessions,
                                pd.Timestamp('2026-10-24'))
    history, hist_rows = compare_allocations(full, days[days >= pd.Timestamp('2021-01-08')], 'history')
    args.out.mkdir(parents=True)
    write_json(args.out / 'metrics.json', dict(short_selection=selection, allocation=dict(validation=validation, history=history)))
    pd.concat([val_rows, hist_rows], ignore_index=True).to_parquet(args.out / 'weekly.parquet', index=False)
    print('done', args.out, flush=True)


if __name__ == '__main__':
    main()
