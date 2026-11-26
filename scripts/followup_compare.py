"""Compare a completed seed-42 run on the revised validation windows."""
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
    fuse_epochs, load_scores, read_short_snapshots, replay, replay_dates,
)
from r1111_common import paired_stats, perf_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sessions', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--b0', type=Path)
    parser.add_argument('--epochs', type=int, nargs='+', default=[2,3,4])
    parser.add_argument('--long-only', action='store_true')
    parser.add_argument('--phase', choices=['validation','history'], default='validation')
    args = parser.parse_args()
    if args.phase == 'history' and args.b0 is None:
        parser.error('--phase history requires a locked --b0 history score directory')
    if args.out.exists():
        raise FileExistsError(args.out)
    def read_scores(path):
        if args.phase == 'validation':
            return load_scores([path], [args.epochs], args.data)
        frame = pd.read_parquet(path/'history_scores.parquet')
        frame['date'] = pd.to_datetime(frame.date)
        return fuse_epochs(frame,args.epochs)
    candidate = read_scores(args.candidate)
    control = read_scores(args.control)
    panel = pd.read_parquet(args.data / 'weekly.parquet')
    panel['date'] = pd.to_datetime(panel.date)
    sessions = pd.read_parquet(args.sessions) if args.sessions else None
    snapshot_end = DEV_CUT if args.phase == 'validation' else panel.date.max()+pd.Timedelta(days=1)
    proxy = attach_short_eligibility(build_proxy_panel(panel, session_data=sessions), read_short_snapshots(snapshot_end))
    dates = replay_dates(evaluation_dates(args.data))
    if args.phase == 'history':
        dates = dates[dates >= pd.Timestamp('2021-01-08')]
    covered = {}
    for venue, suffix in [('SZ', '.SZ'), ('SH', '.SS')]:
        covered[venue] = set(proxy.loc[proxy.symbol.str.endswith(suffix) &
                                       proxy.short_snapshot.notna(), 'date'])
    scopes = [
        ('long', dates, ['L20', 'L40'], None),
        ('short_SZ', dates[dates.isin(covered['SZ'])], ['S10', 'LS50'], 'SZ'),
        ('short_both', dates[(dates.year == 2020) & dates.isin(covered['SZ'] & covered['SH'])],
         ['S10', 'LS50'], 'both'),
    ]
    if args.phase == 'history':
        scopes = [('long', dates, ['L20','L40'], None),
                  ('short_both', dates[dates.isin(covered['SZ'] & covered['SH'])], ['S10','LS50'], 'both')]
    if args.long_only:
        scopes = scopes[:1]
    metrics, weeks = {}, []
    for scope, days, books, venue in scopes:
        source = proxy[proxy.date.isin(days)].copy()
        if venue == 'SZ':
            source['short_ok'] &= source.symbol.str.endswith('.SZ')
        def make(long_scores, short_scores):
            left = long_scores.rename(columns={'score': 'score_long'})
            right = short_scores.rename(columns={'score': 'score_short'})
            both = left.merge(right, on=['date', 'symbol'], validate='one_to_one')
            return source.merge(both, on=['date', 'symbol'], how='left', validate='one_to_one')
        b0_run = args.b0 or ROOT/f'outputs/weekly_architecture_v1/runs/B0_s{args.seed}'
        b0 = read_scores(b0_run)
        a = make(candidate, candidate)
        b = make(control, control)
        route_a, route_b = make(b0, candidate), make(b0, control)
        for book in books:
            for cost in (10., 30.):
                for name, x, y in [('full', a, b), ('B0_long', route_a, route_b)]:
                    if name == 'B0_long' and book not in ('S10', 'LS50'):
                        continue
                    c, _ = replay(x, days, BOOKS[book], cost_bps=cost)
                    p, _ = replay(y, days, BOOKS[book], cost_bps=cost)
                    diff = c.net.to_numpy() - p.net.to_numpy()
                    key = f'{scope}/{book}/{name}/{cost:.0f}'
                    metrics[key] = dict(paired=paired_stats(c.net, p.net, dates=days),
                        candidate=perf_summary(c.net), control=perf_summary(p.net),
                        years={str(year):float(diff[days.year == year].mean()*1e4)
                               for year in sorted(set(days.year))})
                    weeks.append(pd.DataFrame(dict(date=days, comparison=key,
                        candidate=c.net, control=p.net, diff=diff)))
                if book == 'LS50':
                    for borrow in (.08, .12):
                        c, _ = replay(route_a, days, BOOKS[book], cost_bps=cost, borrow_ann=borrow)
                        p, _ = replay(route_b, days, (20, 0, .5, 0.), cost_bps=cost, borrow_ann=borrow)
                        diff = c.net.to_numpy() - p.net.to_numpy()
                        key = f'{scope}/{book}/cash/{cost:.0f}/{borrow:.2f}'
                        metrics[key] = dict(paired=paired_stats(c.net, p.net, dates=days),
                            candidate=perf_summary(c.net), control=perf_summary(p.net),
                            years={str(year):float(diff[days.year == year].mean()*1e4)
                                   for year in sorted(set(days.year))})
                        weeks.append(pd.DataFrame(dict(date=days, comparison=key,
                            candidate=c.net, control=p.net, diff=diff)))
    args.out.mkdir(parents=True)
    (args.out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pd.concat(weeks, ignore_index=True).to_parquet(args.out/'weekly.parquet', index=False)


if __name__ == '__main__':
    main()
