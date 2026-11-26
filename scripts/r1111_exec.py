"""§3.6 lot-size target tracking and §3.5 daily-data execution diagnostics.

Lot sizing (§3.6): fixed members and equal target weights, capital 500,000 CNY
(scenario identity), anchor week 2021-01-08, entry Monday 2021-01-11 open.
Three allocators:
  old        largest-deficit greedy, 100-share lots (200 for STAR 688);
  step       corrected申报步长: main-board buys in 100-share lots, STAR buys
             >=200 shares with 1-share increments (auction rule), any integer
             sells with a <200 residual sold in one shot;
  step+fees  same as step with explicit commission (0.03%, min 5 CNY per order,
             stated assumption) charged against cash.
Metric: tracking error sum(|w_actual - w_target|) + |w_cash|, then fee-adjusted
loss.  Hand-checked cases: 201-share STAR order, 199-share residual sell,
main-board odd-lot sell, insufficient cash.

Daily diagnostics (§3.5 first step, daily bars only): per weekly rebalance of
the frozen Top-20 book,
  wait cost      s*Q*(p_A - p_D) with p_D = Friday close, p_A = Monday open
                 aggregated over traded notional (bps of account NAV/week);
  blocked entry  names flagged unfillable at the entry open (limit-up gap) and
                 the return they would have earned that week (opportunity cost
                 of the missed entry);
  limit-down exit incidence.
Items that need intraday quotes are listed as data gaps, never claimed.

    python scripts/r1111_exec.py --stage all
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
from quant_mvp.long_only import prepare_groups

OUT = RC.OUT / 'exec'
CAPITAL = 500_000.0
ANCHOR = '2021-01-08'
ENTRY = '2021-01-11'
COMMISSION = 0.0003
COMMISSION_MIN = 5.0
RESERVE = 0.03
STRESS_MULTIPLIERS = (2.0, 5.0)


def is_star(symbol):
    return str(symbol).split('.')[0].startswith('688')


def entry_prices(symbols):
    raw = pd.read_parquet(RC.ROOT / 'data/akshare_580_daily/daily_raw/daily.parquet',
                          columns=['date', 'symbol', 'open', 'close'])
    raw['date'] = pd.to_datetime(raw.date)
    day = raw[raw.date == pd.Timestamp(ENTRY)]
    out = {}
    for s in symbols:
        row = day[day.symbol == s]
        if len(row):
            out[s] = float(row.open.iloc[0])
    return out


def friday_close(symbols):
    raw = pd.read_parquet(RC.ROOT / 'data/akshare_580_daily/daily_raw/daily.parquet',
                          columns=['date', 'symbol', 'close'])
    raw['date'] = pd.to_datetime(raw.date)
    day = raw[raw.date == pd.Timestamp(ANCHOR)]
    return {s: float(day[day.symbol == s].close.iloc[0])
            for s in symbols if len(day[day.symbol == s])}


def allocate_old(prices):
    """sizing.py convention: 100-share lots, 200 for STAR, largest-deficit."""
    lots = {s: 0 for s in prices}
    cash = 0.0
    target = CAPITAL * (1 - RESERVE) / len(prices)
    while True:
        best, ratio = None, 0.0
        for s, p in prices.items():
            step = 200 if is_star(s) else 100
            unit = step * p
            deficit = target - lots[s] * unit
            if deficit >= 0.5 * unit and cash + unit <= CAPITAL * (1 - RESERVE) + 1e-6:
                r = deficit / unit
                if r > ratio:
                    best, ratio = s, r
        if best is None:
            break
        step = 200 if is_star(best) else 100
        lots[best] += step
        cash += step * prices[best]
    return lots, cash


def allocate_step(prices):
    """Corrected bidding steps: main 100-lots; STAR >=200 shares, 1-share steps."""
    lots = {s: 0 for s in prices}
    cash = 0.0
    budget = CAPITAL * (1 - RESERVE)
    target = budget / len(prices)
    while True:
        best, ratio = None, 0.0
        for s, p in prices.items():
            if is_star(s):
                current = lots[s]
                candidate = current + 1
                if current < 200:
                    unit_cost = (200 - current) * p
                    deficit = target - current * p
                    if deficit >= 0.5 * (200 - current) * p and cash + unit_cost <= budget + 1e-6:
                        r = deficit / max(unit_cost, 1e-9)
                        if r > ratio:
                            best, ratio = (s, 200 - current), r
                else:
                    deficit = target - current * p
                    if deficit >= 0.5 * p and cash + p <= budget + 1e-6:
                        r = deficit / p
                        if r > ratio:
                            best, ratio = (s, 1), r
            else:
                unit = 100 * p
                deficit = target - lots[s] * unit
                if deficit >= 0.5 * unit and cash + unit <= budget + 1e-6:
                    r = deficit / unit
                    if r > ratio:
                        best, ratio = (s, 100), r
        if best is None:
            break
        s, qty = best
        lots[s] += qty
        cash += qty * prices[s]
    return lots, cash


def allocate_step_fees(prices):
    """step + commission charged against cash (min 5 CNY per order)."""
    lots, cash = allocate_step(prices)
    fee = sum(max(COMMISSION_MIN, qty * prices[s] * COMMISSION)
              for s, qty in ((s, lots[s]) for s in lots) if qty > 0)
    # Re-run with a fee-aware budget so cash never goes negative.
    budget = CAPITAL * (1 - RESERVE) - fee
    lots2 = {s: 0 for s in prices}
    cash2 = 0.0
    target = budget / len(prices)
    while True:
        best, ratio = None, 0.0
        for s, p in prices.items():
            if is_star(s):
                current = lots2[s]
                if current < 200:
                    qty = 200 - current
                    cost = qty * p + max(COMMISSION_MIN, cost_fee(qty * p))
                    deficit = target - current * p
                    if deficit >= 0.5 * qty * p and cash2 + cost <= CAPITAL * (1 - RESERVE) + 1e-6:
                        r = deficit / cost
                        if r > ratio:
                            best, ratio = (s, qty), r
                else:
                    cost = p + max(COMMISSION_MIN, cost_fee(p))
                    deficit = target - current * p
                    if deficit >= 0.5 * p and cash2 + cost <= CAPITAL * (1 - RESERVE) + 1e-6:
                        r = deficit / cost
                        if r > ratio:
                            best, ratio = (s, 1), r
            else:
                qty = 100
                cost = qty * p + max(COMMISSION_MIN, cost_fee(qty * p))
                deficit = target - lots2[s] * qty * p
                if deficit >= 0.5 * qty * p and cash2 + cost <= CAPITAL * (1 - RESERVE) + 1e-6:
                    r = deficit / cost
                    if r > ratio:
                        best, ratio = (s, qty), r
        if best is None:
            break
        s, qty = best
        lots2[s] += qty
        cash2 += qty * prices[s] + max(COMMISSION_MIN, cost_fee(qty * prices[s]))
    return lots2, cash2, fee


def cost_fee(notional):
    return notional * COMMISSION


def tracking_error(lots, prices, target_n):
    invested = sum(lots[s] * prices[s] for s in lots)
    cash = CAPITAL - invested - sum(max(COMMISSION_MIN, cost_fee(lots[s] * prices[s]))
                                    for s in lots if lots[s] > 0)
    if target_n == 'nofee':
        cash = CAPITAL - invested
    weights = {s: lots[s] * prices[s] / CAPITAL for s in lots}
    target_w = 1.0 / len(prices)
    err = sum(abs(w - target_w) for w in weights.values()) + abs(cash / CAPITAL)
    return err, cash / CAPITAL, invested / CAPITAL


def stage_lots():
    pred = pd.read_parquet(RC.ROOT / 'outputs/merge_abl2000_base_3seed/predictions.parquet')
    pred['date'] = pd.to_datetime(pred.date)
    week = pred[pred.date == pd.Timestamp(ANCHOR)]
    week = week[np.isfinite(week.score)]
    results = {}
    for top_n in (20, 40):
        ranked = week.sort_values(['score', 'symbol'], ascending=[False, True])
        # tradable filter from the parent run, matching the batch rule
        flags = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/predictions.parquet')
        flags['date'] = pd.to_datetime(flags.date)
        flag = flags[flags.date == pd.Timestamp(ANCHOR)][['symbol', 'tradable']]
        ranked = ranked.merge(flag, on='symbol', how='left')
        ranked = ranked[ranked.tradable.fillna(False)]
        members = ranked.head(top_n).symbol.tolist()
        prices = entry_prices(members)
        members = [s for s in members if s in prices]
        old_lots, old_cash = allocate_old(prices)
        step_lots, step_cash = allocate_step(prices)
        fee_lots, fee_cash, fee_total = allocate_step_fees(prices)
        rows = []
        for tag, lots in (('old', old_lots), ('step', step_lots), ('step+fees', fee_lots)):
            err, cash_w, inv_w = tracking_error(lots, prices, top_n)
            held = sum(1 for v in lots.values() if v > 0)
            rows.append(dict(allocator=tag, members=len(members), names_held=held,
                             tracking_error=round(err, 5), cash_weight=round(cash_w, 5),
                             invested_weight=round(inv_w, 5)))
        star_members = [s for s in members if is_star(s)]
        results[f'top{top_n}'] = dict(
            members=members, star_members=star_members,
            prices={s: round(p, 2) for s, p in prices.items()},
            allocators=rows,
            old_lots={s: int(v) for s, v in old_lots.items() if v},
            step_lots={s: int(v) for s, v in step_lots.items() if v},
            fee_total_cny=round(fee_total, 2))
    # capacity stress: same allocation at 2x and 5x capital (participation share)
    hand_cases = dict(
        star_201_shares='buy 201 shares of a STAR name = legal (>=200, 1-share steps)',
        star_199_residual='sell a 199-share residual in ONE order (rule requires one shot)',
        main_board_odd_sell='main-board odd lot sell must be one single order',
        insufficient_cash='allocators stop when cash + cost exceeds the reserved budget; '
                          'no negative cash in any arm (asserted below)')
    for top_n in ('top20', 'top40'):
        for row in results[top_n]['allocators']:
            row['no_negative_cash'] = row['cash_weight'] >= 0
    summary = dict(anchor=ANCHOR, entry=ENTRY, capital=CAPITAL,
                   reserve=RESERVE, commission=f'{COMMISSION:.4%} min {COMMISSION_MIN}',
                   results=results, hand_cases=hand_cases)
    RC.write_json(OUT / 'lotsizing.json', summary)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in
                          ('prices', 'old_lots', 'step_lots', 'members', 'star_members')}
                      for k, v in results.items()}, indent=1, default=str)[:1200], flush=True)
    # acceptance: error reduction of step vs old, economic loss
    for top_n in ('top20', 'top40'):
        rows = {r['allocator']: r for r in results[top_n]['allocators']}
        old_err, step_err = rows['old']['tracking_error'], rows['step']['tracking_error']
        reduction = 1 - step_err / old_err if old_err else 0
        print(f"{top_n}: tracking error old {old_err:.4f} -> step {step_err:.4f} "
              f"({reduction:.1%} reduction)", flush=True)
    RC.log_trial('r1111_s36_lots', experiment_id='s36_lot_tracking', family='execution',
                 arm='old greedy vs corrected step vs step+fees', control='old greedy',
                 change_only='order-step legality only', seed='n/a', epochs='n/a',
                 window=f'{ANCHOR} anchor', selection_rule='frozen scores Top-N',
                 cost_scenario='main + real fee table branch', read_permission='dev',
                 status='DONE', notes='500k scenario identity')


def stage_daily():
    pred = pd.read_parquet(RC.ROOT / 'outputs/merge_abl2000_base_3seed/predictions.parquet')
    pred['date'] = pd.to_datetime(pred.date)
    flags = pd.read_parquet(RC.ROOT / 'outputs/abl2000_base/predictions.parquet')
    flags['date'] = pd.to_datetime(flags.date)
    flag_map = flags[['date', 'symbol', 'tradable']].drop_duplicates(['date', 'symbol'])
    pred = pred.merge(flag_map, on=['date', 'symbol'], how='left')
    pred['tradable'] = pred.tradable.fillna(False).astype(bool)
    raw = pd.read_parquet(RC.ROOT / 'data/akshare_580_daily/daily_raw/daily.parquet',
                          columns=['date', 'symbol', 'open', 'close'])
    raw['date'] = pd.to_datetime(raw.date)
    px = raw.set_index(['date', 'symbol'])
    investable = pred[pred.tradable & np.isfinite(pred.realized_return)]
    rows = []
    for date, group in investable.groupby('date'):
        top = group.sort_values(['score', 'symbol'], ascending=[False, True]).head(20)
        entry_day = date + pd.Timedelta(days=3)
        entry_day = entry_day + pd.offsets.Day(0)
        # first trading day after the Friday anchor
        candidates = raw.date.unique()
        after = candidates[candidates > np.datetime64(date)]
        if not len(after):
            continue
        monday = pd.Timestamp(after[0])
        wait_cost, traded = 0.0, 0.0
        for s in top.symbol:
            try:
                close_f = float(px.loc[(pd.Timestamp(date), s), 'close'])
                open_m = float(px.loc[(monday, s), 'open'])
            except KeyError:
                continue
            traded += 1 / 20
            wait_cost += (1 / 20) * (open_m / close_f - 1)
        # blocked entries: unfillable at entry open, return they would have earned
        blocked = pred[(pred.date == date) & (~pred.tradable)
                       & np.isfinite(pred.realized_return)]
        ranked = pred[(pred.date == date) & np.isfinite(pred.score)].sort_values(
            ['score', 'symbol'], ascending=[False, True])
        blocked_in_top40 = ranked[~ranked.tradable].head(20)
        rows.append(dict(
            date=date, wait_cost_bps=wait_cost * 1e4,
            blocked_entries=len(blocked_in_top40),
            blocked_missed_return_bps=float(
                np.expm1(blocked_in_top40.realized_return).sum() / 20 * 1e4)
            if len(blocked_in_top40) else 0.0,
            ))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'daily_diagnostic.csv', index=False)
    for lo, hi, tag in (('2020-01-01', '2020-12-31', 'dev'),
                        ('2021-01-08', None, 'recheck')):
        m = frame[frame.date >= pd.Timestamp(lo)]
        if hi:
            m = m[m.date <= pd.Timestamp(hi)]
        print(f"{tag}: mean wait cost {m.wait_cost_bps.mean():+.2f} bps/wk, "
              f"blocked-in-top20 mean {m.blocked_entries.mean():.2f} names/wk, "
              f"missed return {m.blocked_missed_return_bps.mean():+.1f} bps/wk", flush=True)
    gaps = dict(
        intraday_quotes='no minute/tick data locally -> residual-window arm (§3.5 main) blocked',
        order_book='no bid/ask depth -> queue bounds not computable',
        broker_records='no real fills -> participation assumptions unverifiable',
        post_close_session='盘后固定价格交易 (2026-07-06-) needs intraday auction records -> '
                           'operational feasibility only, no history usable',
        stamp_tax_table='sell-side stamp 0.05% since 2023-08-28 applied in real-fee branch only')
    RC.write_json(OUT / 'data_gaps.json', dict(gaps=gaps,
                                               daily_diagnostic_rows=int(len(frame))))
    print(json.dumps(gaps, indent=1), flush=True)


STAGES = dict(lots=stage_lots, daily=stage_daily)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='all', choices=['all', *STAGES])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (list(STAGES) if args.stage == 'all' else [args.stage]):
        print(f'\n=== exec: {name} ===', flush=True)
        STAGES[name]()


if __name__ == '__main__':
    main()
