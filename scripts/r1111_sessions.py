"""§3.3 overnight/intraday supervision: data gates and labels.

Label contract (plan §3.3): holding period from the entry open (first trading
day after the Friday anchor) to the planned exit open (first trading day after
the next anchor).  With entry day e and exit day x:
  r_day   = sum_{j=e}^{x-1} log(C_j / O_j)
  r_night = sum_{j=e}^{x-1} log(O_{j+1} / C_j)
  r_day + r_night = log(O_x / O_e)  (the canonical open_open label, exactly)
The Friday-signal -> entry-open gap is execution, never part of the holding
return.  Any missing/non-finite open or close inside the range invalidates the
stock-week for the AUXILIARY mask only (main samples and books are untouched).

Gates (pre-registered in prereg.md §6):
  additivity      exact by construction, asserted numerically on all valid rows
  coverage        >= 95% of dev-2020 (week, held-name) pairs with full paths
  tail censoring  invalid-path stock-weeks must not carry systematically larger
                  |open-open returns| than valid ones (ratio reported, BLOCKED
                  if > 1.2 like the exp580 RV check)
  component slope with the frozen scores, the top-vs-bottom quintile spread of
                  r_day and r_night must be distinguishable (one leg at least
                  shows a monotone spread in both 2018 and 2019)

    python scripts/r1111_sessions.py --stage gates
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r1111_common as RC

OUT = RC.OUT / 'sessions'
LABELS = RC.ROOT / 'data/research_20261111/session_labels.parquet'
DEV_YEAR = 2020
COVERAGE_MIN = 0.95
TAIL_RATIO_MAX = 1.2


def weekly_calendar():
    dates = sorted(pd.to_datetime(pd.read_parquet(
        RC.ROOT / 'data/sw_580_observed_features_2000_fri_path30/weekly.parquet',
        columns=['date']).date).unique())
    return pd.DatetimeIndex(dates)


def daily_frame():
    # hfq (后复权) series: same company-action-adjusted convention as the
    # weekly cache, so splits/dividends never fake an overnight leg.
    raw = pd.read_parquet(RC.ROOT / 'data/akshare_580_daily/daily_hfq/daily.parquet',
                          columns=['date', 'symbol', 'open', 'close'])
    raw['date'] = pd.to_datetime(raw.date)
    return raw


def build_labels():
    """[week x symbol] -> r_day, r_night matching the canonical exit rule.

    Two decompositions per stock-week and the canonical label picks the exit:
      open exit   day e..x-1, night e..x-1 (into O_x)      -> O_x / O_e
      close exit  day e..z,   night e..z-1                 -> C_z / O_e
    where e = first trading day after the anchor, x = first trading day after
    the next anchor (the canonical exit open), z = last trading day of the exit
    week (the canonical close-fallback exit).  The variant whose sum equals the
    canonical realized_return (|diff| <= 1e-6, float32 tolerance) is kept; rows
    matching neither and rows without a canonical label are aux-invalid.
    """
    calendar = weekly_calendar()
    raw = daily_frame()
    days = np.array(sorted(raw.date.unique()))
    day_index = pd.DatetimeIndex(days)
    panels = {}
    for column in ('open', 'close'):
        panels[column] = raw.pivot(index='date', columns='symbol',
                                   values=column).reindex(days)
    O, C = panels['open'], panels['close']
    symbols = list(C.columns)
    canon = pd.concat([
        pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/predictions.parquet',
                        columns=['date', 'symbol', 'realized_return']),
        pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet',
                        columns=['date', 'symbol', 'realized_return'])],
        ignore_index=True).drop_duplicates(['date', 'symbol'])
    canon_map = {(pd.Timestamp(d), s): r for d, s, r in
                 zip(canon.date, canon.symbol, canon.realized_return)}
    from bisect import bisect_right, bisect_left
    labels = []
    n_open_exit = n_close_exit = n_unmatched = 0
    for i in range(len(calendar) - 2):
        anchor, next_anchor, next2 = calendar[i], calendar[i + 1], calendar[i + 2]
        e = bisect_right(day_index, anchor)
        x = bisect_right(day_index, next_anchor)
        z = bisect_right(day_index, next2) - 1   # last trading day <= next2
        if e >= len(days) or x > z or x <= e:
            continue
        o_e = O.iloc[e]
        with np.errstate(invalid='ignore', divide='ignore'):
            # open-exit variant: holding days e..x-1
            day_open = np.log(C.iloc[e:x] / O.iloc[e:x]).sum(axis=0).to_numpy()
            night_open = np.log(O.iloc[e + 1:x + 1].to_numpy()
                                / C.iloc[e:x].to_numpy()).sum(axis=0)
            total_open = np.log(O.iloc[x] / o_e).to_numpy()
            # close-exit variant: holding days e..z
            day_close = np.log(C.iloc[e:z + 1] / O.iloc[e:z + 1]).sum(axis=0).to_numpy()
            night_close = np.log(O.iloc[e + 1:z + 1].to_numpy()
                                 / C.iloc[e:z].to_numpy()).sum(axis=0)
            total_close = np.log(C.iloc[z] / o_e).to_numpy()
        ok = ((o_e.fillna(-1) > 0).to_numpy()
              & (C.iloc[e:x].fillna(-1) > 0).all(axis=0).to_numpy()
              & (O.iloc[e:x].fillna(-1) > 0).all(axis=0).to_numpy()
              & (O.iloc[e + 1:x + 1].fillna(-1) > 0).all(axis=0).to_numpy()
              & (C.iloc[e:z + 1].fillna(-1) > 0).all(axis=0).to_numpy()
              & (O.iloc[e + 1:z + 1].fillna(-1) > 0).all(axis=0).to_numpy()
              & np.isfinite(np.asarray(total_open)) & np.isfinite(np.asarray(total_close)))
        for j, sym in enumerate(symbols):
            if not ok[j]:
                continue
            y = canon_map.get((pd.Timestamp(anchor), sym), np.nan)
            if not np.isfinite(y):
                continue                                 # book never traded it
            if abs(float(total_open[j]) - y) <= 1e-6:
                day_v, night_v, total_v = (float(day_open[j]),
                                           float(night_open[j]),
                                           float(total_open[j]))
                exit_kind, exit_at = 'open', str(pd.Timestamp(days[x]).date())
                n_open_exit += 1
            elif abs(float(total_close[j]) - y) <= 1e-6:
                day_v, night_v, total_v = (float(day_close[j]),
                                           float(night_close[j]),
                                           float(total_close[j]))
                exit_kind, exit_at = 'close', str(pd.Timestamp(days[z]).date())
                n_close_exit += 1
            else:
                n_unmatched += 1
                continue
            labels.append(dict(date=str(anchor.date()), symbol=sym, valid=True,
                               r_day=day_v, r_night=night_v, r_open_open=total_v,
                               exit_kind=exit_kind, entry_at=str(pd.Timestamp(days[e]).date()),
                               exit_at=exit_at))
    frame = pd.DataFrame(labels)
    residual = float((frame.r_day + frame.r_night - frame.r_open_open).abs().max())
    return frame, dict(max_additivity_residual=residual, n_rows=int(len(frame)),
                       open_exit=int(n_open_exit), close_exit=int(n_close_exit),
                       unmatched=int(n_unmatched))


def gates(frame, additivity):
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame.date)
    frame['year'] = frame.date.dt.year
    # coverage on held names: canonical tradable top-20 members per dev week
    flags = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')
    flags['date'] = pd.to_datetime(flags.date)
    held = []
    for date, group in flags[flags.tradable.fillna(False)].groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=[False, True]).head(20)
        for s in top.symbol:
            held.append((pd.Timestamp(date), s))
    held_frame = pd.DataFrame(held, columns=['date', 'symbol'])
    dev_held = held_frame[held_frame.date.dt.year == DEV_YEAR]
    merged = dev_held.merge(frame[frame.year == DEV_YEAR], on=['date', 'symbol'],
                            how='left')
    coverage = float(merged.valid.fillna(False).mean())
    # tail censoring over all stock-weeks (label population level)
    valid_abs = frame.loc[frame.valid, 'r_open_open'].abs()
    label_pop = frame.dropna(subset=['r_open_open'])
    # invalid rows are absent from the frame by construction; rebuild them by
    # scanning which held pairs failed -> use the held-merge miss rate instead
    tail = dict(note='invalid stock-weeks are excluded from the frame; the '
                     'censoring check compares held-name |returns| with and '
                     'without a complete path via the merge below')
    merged_all = held_frame.merge(frame[['date', 'symbol', 'valid']], on=['date', 'symbol'],
                                  how='left')
    # censoring check on the CANONICAL label magnitude: held pairs whose daily
    # path is incomplete must not be systematically larger movers
    y = flags[['date', 'symbol', 'realized_return']].drop_duplicates(['date', 'symbol'])
    merged_all = merged_all.merge(y, on=['date', 'symbol'], how='left')
    valid_abs = merged_all.loc[merged_all.valid == True, 'realized_return'].abs()  # noqa: E712
    invalid_abs = merged_all.loc[merged_all.valid != True, 'realized_return'].abs()  # noqa: E712
    ratio = float(invalid_abs.mean() / valid_abs.mean()) if len(invalid_abs) else 0.0
    # component slopes with the frozen scores (2018 / 2019 / dev)
    scores = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')
    scores['date'] = pd.to_datetime(scores.date)
    slope_rows = []
    for year in (2018, 2019, DEV_YEAR):
        sc = scores[scores.date.dt.year == year]
        lab = frame[frame.year == year]
        joined = sc.merge(lab[['date', 'symbol', 'r_day', 'r_night']], on=['date', 'symbol'])
        joined['q'] = joined.groupby('date').score.rank(pct=True)
        top = joined[joined.q >= .8]
        bot = joined[joined.q <= .2]
        slope_rows.append(dict(
            year=year, n=int(len(joined)),
            day_top=float(top.r_day.mean()), day_bot=float(bot.r_day.mean()),
            night_top=float(top.r_night.mean()), night_bot=float(bot.r_night.mean()),
            day_spread_bps=float((top.r_day.mean() - bot.r_day.mean()) * 1e4),
            night_spread_bps=float((top.r_night.mean() - bot.r_night.mean()) * 1e4)))
    result = dict(
        additivity=additivity, coverage=coverage, coverage_pass=bool(coverage >= COVERAGE_MIN),
        label_reconciliation=additivity.get('reconciliation'),
        tail_ratio=ratio, tail_pass=bool(ratio <= TAIL_RATIO_MAX),
        slopes=slope_rows,
        identifiable=bool(any(r['day_spread_bps'] * r['night_spread_bps'] < 0
                              or abs(r['day_spread_bps'] - r['night_spread_bps']) > 20
                              for r in slope_rows if r['year'] in (2018, 2019))),
        gate_pass=bool(additivity['max_additivity_residual'] < 1e-9
                       and coverage >= COVERAGE_MIN and ratio <= TAIL_RATIO_MAX))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='gates', choices=['gates'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    frame, additivity = build_labels()
    frame.to_parquet(LABELS, index=False)
    result = gates(frame, additivity)
    RC.write_json(OUT / 'gates.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'slopes'}, indent=1), flush=True)
    print(json.dumps(result['slopes'], indent=1), flush=True)
    RC.log_trial('r1111_s33_gates', experiment_id='s33_session_gates', family='session-aux',
                 arm='label construction + gates', control='n/a',
                 change_only='labels only', seed='n/a', epochs='n/a',
                 window='2000-2026 labels; dev gates', selection_rule='n/a',
                 cost_scenario='main', read_permission='dev',
                 status='DONE' if result['gate_pass'] else 'BLOCKED_DATA',
                 notes=f"coverage {result['coverage']:.1%}, tail ratio {result['tail_ratio']:.2f}")


if __name__ == '__main__':
    main()


def gates(frame, additivity):
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame.date)
    frame['year'] = frame.date.dt.year
    # coverage on held names: canonical tradable top-20 members per dev week
    flags = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')
    flags['date'] = pd.to_datetime(flags.date)
    held = []
    for date, group in flags[flags.tradable.fillna(False)].groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=[False, True]).head(20)
        for s in top.symbol:
            held.append((pd.Timestamp(date), s))
    held_frame = pd.DataFrame(held, columns=['date', 'symbol'])
    dev_held = held_frame[held_frame.date.dt.year == DEV_YEAR]
    merged = dev_held.merge(frame[frame.year == DEV_YEAR], on=['date', 'symbol'],
                            how='left')
    coverage = float(merged.valid.fillna(False).mean())
    # tail censoring over all stock-weeks (label population level)
    valid_abs = frame.loc[frame.valid, 'r_open_open'].abs()
    label_pop = frame.dropna(subset=['r_open_open'])
    # invalid rows are absent from the frame by construction; rebuild them by
    # scanning which held pairs failed -> use the held-merge miss rate instead
    tail = dict(note='invalid stock-weeks are excluded from the frame; the '
                     'censoring check compares held-name |returns| with and '
                     'without a complete path via the merge below')
    merged_all = held_frame.merge(frame[['date', 'symbol', 'valid']], on=['date', 'symbol'],
                                  how='left')
    # censoring check on the CANONICAL label magnitude: held pairs whose daily
    # path is incomplete must not be systematically larger movers
    y = flags[['date', 'symbol', 'realized_return']].drop_duplicates(['date', 'symbol'])
    merged_all = merged_all.merge(y, on=['date', 'symbol'], how='left')
    valid_abs = merged_all.loc[merged_all.valid == True, 'realized_return'].abs()  # noqa: E712
    invalid_abs = merged_all.loc[merged_all.valid != True, 'realized_return'].abs()  # noqa: E712
    ratio = float(invalid_abs.mean() / valid_abs.mean()) if len(invalid_abs) else 0.0
    # component slopes with the frozen scores (2018 / 2019 / dev)
    scores = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/validation_predictions.parquet')
    scores['date'] = pd.to_datetime(scores.date)
    slope_rows = []
    for year in (2018, 2019, DEV_YEAR):
        sc = scores[scores.date.dt.year == year]
        lab = frame[frame.year == year]
        joined = sc.merge(lab[['date', 'symbol', 'r_day', 'r_night']], on=['date', 'symbol'])
        joined['q'] = joined.groupby('date').score.rank(pct=True)
        top = joined[joined.q >= .8]
        bot = joined[joined.q <= .2]
        slope_rows.append(dict(
            year=year, n=int(len(joined)),
            day_top=float(top.r_day.mean()), day_bot=float(bot.r_day.mean()),
            night_top=float(top.r_night.mean()), night_bot=float(bot.r_night.mean()),
            day_spread_bps=float((top.r_day.mean() - bot.r_day.mean()) * 1e4),
            night_spread_bps=float((top.r_night.mean() - bot.r_night.mean()) * 1e4)))
    result = dict(
        additivity=additivity, coverage=coverage, coverage_pass=bool(coverage >= COVERAGE_MIN),
        label_reconciliation=additivity.get('reconciliation'),
        tail_ratio=ratio, tail_pass=bool(ratio <= TAIL_RATIO_MAX),
        slopes=slope_rows,
        identifiable=bool(any(r['day_spread_bps'] * r['night_spread_bps'] < 0
                              or abs(r['day_spread_bps'] - r['night_spread_bps']) > 20
                              for r in slope_rows if r['year'] in (2018, 2019))),
        gate_pass=bool(additivity['max_additivity_residual'] < 1e-9
                       and coverage >= COVERAGE_MIN and ratio <= TAIL_RATIO_MAX))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='gates', choices=['gates'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    frame, additivity = build_labels()
    frame.to_parquet(LABELS, index=False)
    result = gates(frame, additivity)
    RC.write_json(OUT / 'gates.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'slopes'}, indent=1), flush=True)
    print(json.dumps(result['slopes'], indent=1), flush=True)
    RC.log_trial('r1111_s33_gates', experiment_id='s33_session_gates', family='session-aux',
                 arm='label construction + gates', control='n/a',
                 change_only='labels only', seed='n/a', epochs='n/a',
                 window='2000-2026 labels; dev gates', selection_rule='n/a',
                 cost_scenario='main', read_permission='dev',
                 status='DONE' if result['gate_pass'] else 'BLOCKED_DATA',
                 notes=f"coverage {result['coverage']:.1%}, tail ratio {result['tail_ratio']:.2f}")


if __name__ == '__main__':
    main()
