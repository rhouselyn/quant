"""Select best epochs by standalone validation net Sharpe and replay each leg."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from followup_combo_controls import (
    BOOK, BOOKS, CASH, COSTS, DEV_CUT, OUT as PREVIOUS, ROOT, RUNS, SESSIONS, WINDOWS,
    both_markets, fuse_epochs, fuse_seeds, proxy_and_days, replay, route, scores, stats, write_json,
)
from r1111_common import perf_summary
from ensemble_best_window import window_for3

OUT = PREVIOUS.parent / 'single_epoch_by_leg_v1'
LEGACY_WINDOW_OUT = PREVIOUS.parent / 'best_window_by_leg_v1'
WINDOW_OUT = PREVIOUS.parent / 'best_win3_by_leg_v1'
DIRECT_OUT = PREVIOUS.parent / 'direct_win3_by_leg_v1'
SPLIT = pd.Timestamp('2021-01-08')


def select(proxy, days, win3=False):
    long_days = days[days.isin(proxy.loc[proxy.exit_at.lt(SPLIT), 'date'])]
    short_days = both_markets(proxy, long_days[long_days.year == 2020])
    selected, trials = {}, {}
    for seed in WINDOWS:
        for name, model, book, fit_days in (
            ('B0_long', 'B0', 'L20', long_days),
            ('CS_short', 'CS', 'S10', short_days),
            ('CS_long_control', 'CS', 'L20', long_days),
        ):
            data = pd.read_parquet(RUNS / 'runs' / f'{model}_s{seed}' / 'dev_scores.parquet')
            data['date'] = pd.to_datetime(data.date)
            source = proxy[proxy.date.isin(fit_days)]
            if set(data.epoch) != set(range(1, 9)):
                raise ValueError(f'{model} seed {seed}: expected all eight checkpoints')
            candidates = ([tuple(range(first, first + 3)) for first in range(1, 7)] if win3
                          else [(epoch,) for epoch in range(1, 9)])
            data = data[data.date.isin(fit_days)]
            perf = {}
            for candidate in candidates:
                frame = fuse_epochs(data, candidate) if win3 else data.loc[
                    data.epoch.eq(candidate[0]), ['date', 'symbol', 'score']]
                net, _ = replay(route(source, frame, frame), fit_days, BOOKS[book])
                key = '-'.join(map(str, candidate)) if win3 else candidate[0]
                perf[key] = perf_summary(net.net)
            best = max(perf, key=lambda key: perf[key]['sharpe'])
            selected.setdefault(name, {})[seed] = list(map(int, best.split('-'))) if win3 else best
            trials.setdefault(name, {})[seed] = perf
    key = 'windows' if win3 else 'epochs'
    return dict(**{key: selected}, trials=trials, long_weeks=len(long_days), short_weeks=len(short_days),
                last_long_label=str(proxy.loc[proxy.date.eq(long_days[-1]), 'exit_at'].iloc[0].date()),
                cost_bps=10, borrow_ann=.08)


def export_history(out, windows):
    files, missing = {}, []
    for seed in WINDOWS:
        for model in ('B0', 'CS'):
            name = f'{model}_s{seed}'
            epochs = {epoch for key, chosen in windows.items() if key.startswith(model + '_')
                      for epoch in chosen[str(seed)]}
            paths = {RUNS / 'eval' / f'history_{name}' / 'history_scores.parquet': WINDOWS[seed]}
            if model == 'CS' and seed != 44:
                paths[PREVIOUS / 'history_scores' / name / 'history_scores.parquet'] = [5, 6, 7]
            single_export = OUT / 'history_scores' / name
            if out != OUT and (single_export / 'history_meta.json').is_file():
                paths[single_export / 'history_scores.parquet'] = json.loads(
                    (single_export / 'history_meta.json').read_text(encoding='utf-8'))['epochs']
            if out != OUT:
                for prior in (LEGACY_WINDOW_OUT, WINDOW_OUT):
                    export = prior / 'history_scores' / name
                    if out != prior and (export / 'history_meta.json').is_file():
                        paths[export / 'history_scores.parquet'] = json.loads(
                            (export / 'history_meta.json').read_text(encoding='utf-8'))['epochs']
            for path, available in paths.items():
                if path.exists():
                    for epoch in epochs.intersection(available):
                        files[name, epoch] = path
            remaining = sorted(epoch for epoch in epochs if (name, epoch) not in files)
            if remaining:
                cfg = RUNS / 'configs' / f'{name}.yaml'
                run = RUNS / 'runs' / name
                missing.append(dict(run=str(run), config=str(cfg), epochs=remaining,
                    config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(), checkpoint_sha256={
                        str(epoch): hashlib.sha256((run / f'epoch_{epoch}.pt').read_bytes()).hexdigest()
                        for epoch in remaining}))
                for epoch in remaining:
                    files[name, epoch] = out / 'history_scores' / name / 'history_scores.parquet'
    lock = out / 'history_lock.json'
    purpose = ('Validation-only single-epoch selection' if all(len(epochs) == 1 for chosen in windows.values()
               for epochs in chosen.values()) else 'Validation-only per-leg checkpoint selection')
    declaration = dict(purpose=purpose, runs=missing,
                       sources={f'{name}/{epoch}': str(path) for (name, epoch), path in files.items()})
    if lock.exists():
        if json.loads(lock.read_text(encoding='utf-8')) != declaration:
            raise ValueError(f'history export plan changed: {lock}')
    else:
        write_json(lock, declaration)
    for row in missing:
        output = out / 'history_scores' / Path(row['run']).name
        if (output / 'history_scores.parquet').exists():
            continue
        subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_weekly_architecture.py'), 'history-scores',
                        '--cfg', row['config'], '--run', row['run'], '--lock', str(lock), '--out', str(output)],
                       check=True, cwd=ROOT)
    return files


def replay_windows(out, windows, prefix, proxy, dates, short_dates, phase, files=None):
    long_source = proxy[proxy.date.isin(dates)]
    combo_source = proxy[proxy.date.isin(short_dates)]
    fused = {}
    for key, chosen in windows.items():
        model = key.split('_')[0]
        frames = []
        for seed, epochs in chosen.items():
            by_path = {}
            for epoch in epochs:
                path = (files[f'{model}_s{seed}', epoch] if files is not None else
                        RUNS / 'runs' / f'{model}_s{seed}' / 'dev_scores.parquet')
                by_path.setdefault(path, []).append(epoch)
            frame = pd.concat([pd.read_parquet(path, filters=[('epoch', 'in', subset)])
                               for path, subset in by_path.items()], ignore_index=True)
            frame['date'] = pd.to_datetime(frame.date)
            if phase == 'validation':
                frame = frame[frame.date.isin(dates)]
            frames.append(fuse_epochs(frame, epochs))
        fused[key] = fuse_seeds(frames)
    long, short = scores(phase, 'B0'), scores(phase, 'CS')
    best_l, best_s, same_objective = [fused[k] for k in ('B0_long', 'CS_short', 'CS_long_control')]
    change_long, change_short, change_both = f'{prefix}_long', f'{prefix}_short', f'both_{prefix}'
    routes = {name: route(combo_source, l, s) for name, l, s in (
        ('fixed', long, short), (change_long, best_l, short), (change_short, long, best_s),
        (change_both, best_l, best_s), ('both_selected_on_long', best_l, same_objective),
    )}
    legs = {
        'long': (dates, BOOKS['L20'], route(long_source, best_l, best_l), route(long_source, long, long)),
        'short': (short_dates, BOOKS['S10'], routes[change_short], routes['fixed']),
        'short_vs_long_objective': (short_dates, BOOKS['S10'], routes[change_both], routes['both_selected_on_long']),
    }
    result, weekly = {}, []
    for cost, borrow in COSTS:
        key = f'{cost}/{borrow:.2f}'
        report = result[key] = {}
        for name, (days, book, candidate, control) in legs.items():
            a, _ = replay(candidate, days, book, cost_bps=cost, borrow_ann=borrow)
            b, _ = replay(control, days, book, cost_bps=cost, borrow_ann=borrow)
            report[name] = stats(a, b, days)
            weekly.append(a.assign(arm=name, cost=cost, borrow=borrow, control_net=b.net))
        replayed = {name: replay(frame, short_dates, BOOK, cost_bps=cost, borrow_ann=borrow)[0]
                    for name, frame in routes.items()}
        cash_fixed, _ = replay(routes['fixed'], short_dates, CASH, cost_bps=cost, borrow_ann=borrow)
        cash_selected, _ = replay(routes[change_both], short_dates, CASH, cost_bps=cost, borrow_ann=borrow)
        for name, a in replayed.items():
            cash = cash_fixed if name in ('fixed', change_short) else cash_selected
            report[name] = dict(vs_fixed=stats(a, replayed['fixed'], short_dates), vs_cash=stats(a, cash, short_dates))
            weekly.append(a.assign(arm=name, cost=cost, borrow=borrow, control_net=replayed['fixed'].net))
        report[f'{change_both}_vs_both_selected_on_long'] = stats(replayed[change_both],
            replayed['both_selected_on_long'], short_dates)
    filename = 'weekly.parquet' if phase == 'history' else 'validation_weekly.parquet'
    pd.concat(weekly, ignore_index=True).to_parquet(out / filename, index=False)
    write_json(out / f'{phase}.json', result)


def evaluate(out, windows, sessions, prefix):
    if prefix == 'window':
        if not all(len(epochs) == 3 for chosen in windows.values() for epochs in chosen.values()):
            raise ValueError('window replay requires three checkpoints per leg and seed')
        if not (out / 'validation.json').exists():
            dev, dates = proxy_and_days(RUNS / 'dev_data', sessions, DEV_CUT)
            dates = dates[dates.isin(dev.loc[dev.exit_at.lt(SPLIT), 'date'])]
            short_dates = both_markets(dev, dates[dates.year == 2020])
            replay_windows(out, windows, prefix, dev, dates, short_dates, 'validation')
            print('win3 validation replay complete', flush=True)
    files = export_history(out, windows)
    full, dates = proxy_and_days(ROOT / 'data/sw_580_observed_features_2000_fri_path30', sessions,
                                pd.Timestamp('2026-10-24'))
    dates = dates[dates >= SPLIT]
    replay_windows(out, windows, prefix, full, dates, both_markets(full, dates), 'history', files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--history', action='store_true')
    mode.add_argument('--best-window', action='store_true')
    mode.add_argument('--direct-win3', action='store_true')
    args = parser.parse_args()
    args.out = args.out or (DIRECT_OUT if args.direct_win3 else WINDOW_OUT if args.best_window else OUT)
    sessions = pd.read_parquet(SESSIONS)
    selection = args.out / 'selection.json'
    if args.best_window or args.direct_win3:
        if (args.out / 'history.json').exists():
            raise FileExistsError(args.out / 'history.json')
        if selection.exists():
            selected = json.loads(selection.read_text(encoding='utf-8'))
        elif args.direct_win3:
            dev, days = proxy_and_days(RUNS / 'dev_data', sessions, DEV_CUT)
            selected = select(dev, days, win3=True)
        else:
            best = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))['epochs']
            selected = dict(epochs=best, windows={leg: {seed: window_for3(epoch, 8) for seed, epoch in seeds.items()}
                                                  for leg, seeds in best.items()})
        if not selection.exists():
            write_json(selection, selected)
        windows = {leg: {str(seed): epochs for seed, epochs in seeds.items()}
                   for leg, seeds in selected['windows'].items()}
        print('frozen win3', windows, flush=True)
        evaluate(args.out, windows, sessions, 'window')
    elif args.history:
        if (args.out / 'history.json').exists():
            raise FileExistsError(args.out / 'history.json')
        best = json.loads(selection.read_text(encoding='utf-8'))['epochs']
        evaluate(args.out, {leg: {seed: [epoch] for seed, epoch in seeds.items()}
                            for leg, seeds in best.items()}, sessions, 'single')
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        dev, days = proxy_and_days(RUNS / 'dev_data', sessions, DEV_CUT)
        result = select(dev, days)
        args.out.mkdir(parents=True)
        write_json(selection, result)
        print('selected', result['epochs'], 'validation weeks', result['long_weeks'], result['short_weeks'], flush=True)


if __name__ == '__main__':
    main()
