"""Replay the research baseline and stored challengers on the corrected calendar."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_weekly_architecture import (
    BOOKS, DEV_CUT, attach_short_eligibility, build_proxy_panel, evaluation_dates,
    fuse_epochs, fuse_seeds, read_short_snapshots, replay, replay_dates,
)
from r1111_common import paired_stats, perf_summary

RUNS = ROOT/'outputs/weekly_architecture_v1'
FOLLOWUP = ROOT/'outputs/weekly_followup_v1'
SESSIONS = FOLLOWUP/'cache/open_sessions.parquet'
WINDOWS = {42:[2,3,4], 43:[1,2,3], 44:[5,6,7]}
COMBO_LONG = 'B0'
COMBO_SHORT = 'CS_WIN3'
CS_WIN3 = [4, 5, 6]
V4_BORROW = .0835


def scores(phase, arm):
    members = []
    for seed, window in WINDOWS.items():
        if phase == 'validation':
            path = RUNS/'runs'/f'{arm}_s{seed}'/'dev_scores.parquet'
        else:
            prefix = 'history' if arm in ('B0', 'CS') else 'histall'
            path = RUNS/'eval'/f'{prefix}_{arm}_s{seed}'/'history_scores.parquet'
            if arm == 'P64' and seed == 44 and not path.exists():
                path = ROOT/'outputs/weekly_followup_v1/eval/P64_s44_history_a1/history_scores.parquet'
        if not path.exists():
            return None
        data = pd.read_parquet(path)
        data['date'] = pd.to_datetime(data.date)
        members.append(fuse_epochs(data, window))
    return fuse_seeds(members)


def cs_win3_scores(phase):
    members = []
    for seed in WINDOWS:
        name = f'CS_s{seed}'
        if phase == 'validation':
            frame = pd.read_parquet(RUNS/'runs'/name/'dev_scores.parquet', filters=[('epoch', 'in', CS_WIN3)])
        else:
            original = RUNS/'eval'/f'history_{name}'/'history_scores.parquet'
            exports = FOLLOWUP/'eval'
            later = exports/'combo_controls_v1/history_scores'/name/'history_scores.parquet'
            fourth = {42: original,
                      43: exports/'single_epoch_by_leg_v1/history_scores'/name/'history_scores.parquet',
                      44: exports/'best_window_by_leg_v1/history_scores'/name/'history_scores.parquet'}[seed]
            frame = pd.concat([pd.read_parquet(fourth, filters=[('epoch', '==', CS_WIN3[0])]),
                               pd.read_parquet(original if seed == 44 else later,
                                               filters=[('epoch', 'in', CS_WIN3[1:])])], ignore_index=True)
        frame['date'] = pd.to_datetime(frame.date)
        members.append(fuse_epochs(frame, CS_WIN3))
    return fuse_seeds(members)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sessions', type=Path, default=SESSIONS)
    parser.add_argument('--baseline', choices=('v3', 'v4'), default='v4')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    default_output = 'baseline_v4_research_835' if args.baseline == 'v4' else 'baseline_v3_research'
    args.out = args.out or ROOT/'outputs'/default_output
    combo_short = COMBO_SHORT if args.baseline == 'v4' else 'CS'
    main_borrow = V4_BORROW if args.baseline == 'v4' else .08
    if args.out.exists():
        raise FileExistsError(args.out)
    sessions = pd.read_parquet(args.sessions)
    summaries, weekly = {}, []

    def record(key, days, candidate, control):
        diff = candidate.net.to_numpy() - control.net.to_numpy()
        summaries[key] = dict(paired=paired_stats(candidate.net, control.net, dates=days),
            candidate=perf_summary(candidate.net), control=perf_summary(control.net),
            years={str(y):float(diff[days.year==y].mean()*1e4) for y in sorted(set(days.year))})
        weekly.append(pd.DataFrame(dict(date=days, comparison=key,
            candidate=candidate.net, control=control.net, diff=diff)))

    for phase, directory in [('validation', RUNS/'dev_data'),
                             ('history', ROOT/'data/sw_580_observed_features_2000_fri_path30')]:
        panel = pd.read_parquet(directory/'weekly.parquet')
        panel['date'] = pd.to_datetime(panel.date)
        proxy = build_proxy_panel(panel, session_data=sessions)
        snapshots = read_short_snapshots(DEV_CUT if phase == 'validation'
                                        else panel.date.max() + pd.Timedelta(days=1))
        proxy = attach_short_eligibility(proxy, snapshots)
        dates = replay_dates(evaluation_dates(directory))
        if phase == 'history':
            dates = dates[dates >= pd.Timestamp('2021-01-08')]
        values = {name:scores(phase, name) for name in ('B0','W20','W80','CS','JOIN_CS_P64','P64','Q2')}
        if combo_short == COMBO_SHORT:
            values[COMBO_SHORT] = cs_win3_scores(phase)
        for name in (COMBO_LONG, 'CS', combo_short):
            if values[name] is None:
                raise FileNotFoundError(f'{phase}: missing required {name} baseline scores')

        def make(long_name, short_name):
            left = values[long_name].rename(columns={'score':'score_long'})
            right = values[short_name].rename(columns={'score':'score_short'})
            both = left.merge(right, on=['date','symbol'], validate='one_to_one')
            return proxy.merge(both, on=['date','symbol'], how='left', validate='one_to_one')

        combo_baseline = make(COMBO_LONG, combo_short)
        legacy_baseline = make(COMBO_LONG, 'B0')
        combo_replays = {}
        comparisons = [('W20','L40'),('W80','L20'),('CS','L40'),('Q2','L40'),('CS','S10'),('P64','S10'),
                       (f'{COMBO_LONG}+{combo_short}','LS50')]
        if combo_short == COMBO_SHORT:
            comparisons += [(COMBO_SHORT, 'S10'), (f'{COMBO_LONG}+CS', 'LS50')]
        comparisons += [('B0+JOIN_CS_P64','LS50'),('B0+P64','LS50')]
        for arm, book in comparisons:
            long = COMBO_LONG if book == 'LS50' else arm
            short = arm.removeprefix('B0+')
            if values[long] is None or values[short] is None:
                print(f'{phase}/{arm}: missing historical scores', flush=True)
                continue
            candidate = combo_baseline if book == 'LS50' and short == combo_short else make(long, short)
            days = dates
            if phase == 'validation' and book in ('S10','LS50'):
                covered = [set(proxy.loc[proxy.symbol.str.endswith(suffix) &
                           proxy.short_snapshot.notna(),'date']) for suffix in ('.SS','.SZ')]
                days = dates[(dates.year==2020)&dates.isin(covered[0]&covered[1])]
            if book == 'LS50':
                # The replay requires both scores for long selection. Reject changed
                # coverage so a short challenger cannot silently change the long book.
                expected = legacy_baseline.loc[legacy_baseline.date.isin(days), 'score_long']
                actual = candidate.loc[candidate.date.isin(days), ['score_long', 'score_short']]
                if (not actual.score_long.equals(expected)
                        or not np.isfinite(actual.score_short[expected.notna()]).all()):
                    raise ValueError(f'{phase}/{arm}: inconsistent B0 long score coverage')
            for cost in (10.,30.):
                a, _ = replay(candidate, days, BOOKS[book], cost_bps=cost, borrow_ann=main_borrow)
                b, _ = replay(legacy_baseline, days, BOOKS[book], cost_bps=cost, borrow_ann=main_borrow)
                record(f'{phase}/{arm}/{book}/{cost:.0f}', days, a, b)
                if book == 'LS50':
                    for borrow in (main_borrow, .12):
                        if borrow == main_borrow:
                            net = a
                        else:
                            net, _ = replay(candidate, days, BOOKS[book], cost_bps=cost, borrow_ann=borrow)
                        cell = (cost, borrow)
                        if short == combo_short:
                            cash, _ = replay(legacy_baseline, days, (20,0,.5,0.), cost_bps=cost)
                            combo_replays[cell] = (net, cash)
                        reference, cash = combo_replays[cell]
                        key = f'{phase}/{arm}/{book}'
                        scenario = f'{cost:.0f}/{borrow}'
                        record(f'{key}/cash/{scenario}', days, net, cash)
                        if short != combo_short:
                            record(f'{key}/vs-{combo_short}/{scenario}', days, net, reference)
                        if combo_short == COMBO_SHORT and short == 'CS':
                            new_key = f'{phase}/{COMBO_LONG}+{combo_short}/{book}'
                            record(f'{new_key}/vs-v3/{scenario}', days, reference, net)
        print(f'{phase} done', flush=True)
    args.out.mkdir(parents=True)
    (args.out/'metrics.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    pd.concat(weekly,ignore_index=True).to_parquet(args.out/'weekly.parquet',index=False)


if __name__ == '__main__':
    main()
