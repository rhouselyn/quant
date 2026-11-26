"""Prepare, replay and compare the registered weekly CSI 300 option experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from io_weekly_data import MULTIPLIER, RELEASE, TICK, daily_features, prepare
from quant_mvp.long_only import performance
from r1111_common import ROOT, sha256, write_json

OUT = ROOT / "outputs/io_weekly_v1"
CAPITAL = 1_000_000
COSTS = {"base": (15., 1), "stress": (30., 2)}
TEMPLATES = {"bull": (("C", 0., 1), ("C", .05, -1)),
             "bear": (("P", 0., 1), ("P", -.05, -1)),
             "straddle": (("C", 0., 1), ("P", 0., 1)),
             "protect": (("P", 0., 1),)}
BOOK = ROOT / "outputs/rolling_anchor_rerank_v1/report/weekly.parquet"
INDEX_URL = "https://finance.sina.com.cn/realstock/company/sh000300/hisdata/klc_kl.js"


def fetch_index(out):
    import akshare
    import requests

    raw = out / "index_sina_response.js"
    if not raw.is_file():
        response = requests.get(INDEX_URL, params={"d": "2026_11_19"}, timeout=25)
        response.raise_for_status()
        raw.write_bytes(response.content)
    decoder = akshare.stock_zh_index_daily.__globals__
    js = decoder["py_mini_racer"].MiniRacer()
    js.eval(decoder["hk_js_decode"])
    payload = json.loads(raw.read_text(encoding="ascii").partition("=")[2].partition(";")[0].strip())
    index = pd.DataFrame(js.call("d", payload))
    if not {"date", "open", "close"} <= set(index):
        raise ValueError("index response did not contain a CSI 300 price tape")
    index.to_parquet(out / "index_sina.parquet", index=False)


def read_index(out):
    index = pd.read_parquet(out / "index_sina.parquet")
    index.date = pd.to_datetime(index.date, utc=True).dt.tz_localize(None)
    return index.set_index("date", verify_integrity=True).sort_index().loc[:"2026-11-18"]


def calendar(dates):
    groups = dates.to_series().groupby(dates.to_period("W-FRI")).agg(["min", "max"])
    result = pd.DataFrame(dict(date=groups["max"], entry=groups["min"].shift(-1),
                               exit=groups["min"].shift(-2))).reset_index(drop=True)
    result["phase"] = np.where(result.date.dt.year <= 2022, "train",
                               np.where(result.date.dt.year <= 2025, "validation", "historical"))
    boundary = pd.to_datetime(result.phase.map(dict(train="2023-01-01", validation="2026-01-01",
                                                    historical="2026-11-19")))
    result["mature"] = result.exit.lt(boundary)
    return result


def candidates(chain, day):
    dte = (chain.expiry - day).dt.days
    chain = chain[chain.forward.notna() & chain.settlement.gt(0) & chain.open.gt(0) &
                  chain.volume_contracts.ge(10) & dte.between(21, 45)]
    if chain.empty:
        return {}
    expiry = min(chain.expiry.unique(), key=lambda x: (abs((x - day).days - 30), x))
    chain = chain[chain.expiry.eq(expiry)]
    forward = float(chain.forward.iloc[0])
    result = {}
    for name, template in TEMPLATES.items():
        legs = []
        for side, offset, sign in template:
            pool = chain[chain.call_put.eq(side)]
            if sign < 0 and legs:
                pool = pool[(pool.strike - legs[0][2]) * np.sign(offset) > 0]
            if pool.empty:
                break
            kth = (pool.assign(distance=(pool.strike - forward * (1 + offset)).abs())
                   .sort_values(["distance", "strike"]).iloc[0])
            legs.append((kth.symbol, sign, float(kth.strike), side, float(kth.settlement),
                         float(kth.delta), expiry))
        if len(legs) == len(template) and (name != "straddle" or legs[0][2] == legs[1][2]):
            result[name] = legs
    return result


def margin(legs, index_level, mark):
    total = 0.
    for (_, sign, strike, side, _, _, _), price in zip(legs, mark):
        if sign < 0:
            otm = max(0, (strike - index_level) * (1 if side == "C" else -1))
            floor = .05 * (index_level if side == "C" else strike)
            total += (price + max(.10 * index_level - otm, floor)) * MULTIPLIER
    return total


def cash_flow(prices, signs, opening, fee, ticks):
    direction = signs if opening else -signs
    fills = np.maximum(TICK, prices + TICK * ticks * direction)
    return float(-np.dot(direction, fills) * MULTIPLIER - fee * len(signs))


def trade(legs, week, open_, settle, spot, dates, fee, ticks):
    symbols, signs, _, _, marks, delta, expiries = zip(*legs)
    signs, marks = np.array(signs), np.array(marks)
    record = dict(status="pending", lots=0, pnl=np.nan, gross=np.nan, cost=np.nan, entry_debit=np.nan,
                  exit_cash=np.nan, marked_pnl=np.nan, actual_exit=pd.NaT, initial_margin=np.nan,
                  peak_margin=np.nan, delta=float(np.dot(signs, delta)),
                  symbols="|".join(symbols), signs="|".join(map(str, signs)))
    if pd.isna(week.entry) or pd.isna(week.exit):
        return record, []
    signal_flow = cash_flow(marks, signs, True, fee, ticks)
    record["signal_debit"] = -signal_flow
    record["initial_margin"] = margin(legs, spot.at[week.date, "close"], marks)
    status = None
    entry = open_.loc[week.entry, list(symbols)].to_numpy(float)
    entry_flow = cash_flow(entry, signs, True, fee, ticks)
    if not (entry > 0).all():
        status = "entry_unavailable"
    elif not (0 < -entry_flow <= .03 * CAPITAL and -entry_flow <= 1.25 * -signal_flow and
              -entry_flow + record["initial_margin"] <= .20 * CAPITAL):
        status = "entry_limit"
    if status:
        record.update(status=status, pnl=0., gross=0., cost=0., entry_debit=0., exit_cash=0., marked_pnl=0.)
        return record, []
    expiry = min(expiries)
    for date in dates[(dates >= week.exit) & (dates <= expiry)]:
        at_expiry = date == expiry
        exit_prices = (settle if at_expiry else open_).loc[date, list(symbols)].to_numpy(float)
        if not (np.isfinite(exit_prices).all() if at_expiry else (exit_prices > 0).all()):
            continue
        if at_expiry:
            # shortcut: use public exercise-fee threshold, use account instructions when available.
            cash = float(np.dot(signs, np.where(exit_prices * MULTIPLIER > 2, exit_prices, 0)) * MULTIPLIER
                         - 2 * (exit_prices * MULTIPLIER > 2).sum())
        else:
            cash = cash_flow(exit_prices, signs, False, fee, ticks)
        gross = float(np.dot(signs, exit_prices - entry) * MULTIPLIER)
        mark = settle.loc[week.exit, list(symbols)].to_numpy(float)
        mark_cash = cash_flow(mark, signs, False, fee, ticks) if date > week.exit else cash
        peak_margin = max(margin(legs, spot.at[d, "close"], settle.loc[d, list(symbols)])
                          for d in dates[(dates >= week.entry) & (dates <= date)])
        status = "expiry" if at_expiry else ("delayed_exit" if date > week.exit else "filled")
        record.update(status=status, lots=1, pnl=entry_flow + cash, gross=gross,
                      cost=gross - entry_flow - cash, entry_debit=-entry_flow, exit_cash=cash,
                      marked_pnl=entry_flow + mark_cash, actual_exit=date, peak_margin=peak_margin)
        leg_rows = []
        for (symbol, sign, strike, side, mark, _, _), enter, leave in zip(legs, entry, exit_prices):
            open_cash = cash_flow(np.array([enter]), np.array([sign]), True, fee, ticks)
            close_cash = (float(sign * leave * MULTIPLIER - 2) if leave * MULTIPLIER > 2 else 0.) if at_expiry else (
                cash_flow(np.array([leave]), np.array([sign]), False, fee, ticks))
            leg_rows.append(dict(date=week.date, entry=week.entry, exit=date, symbol=symbol, sign=sign,
                                 strike=strike, side=side, signal_settlement=mark, entry_proxy=enter,
                                 exit_proxy=leave, entry_cash=open_cash, exit_cash=close_cash))
        assert np.isclose(sum(x["entry_cash"] + x["exit_cash"] for x in leg_rows), record["pnl"])
        return record, leg_rows
    mark_day = dates[-1]
    values = settle.loc[mark_day, list(symbols)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"unpriceable open option position {week.date} {symbols}")
    mark_cash = cash_flow(values, signs, False, fee, ticks)
    record.update(status="open_at_cutoff", lots=1, entry_debit=-entry_flow, marked_pnl=entry_flow + mark_cash)
    return record, []


def fixed(out):
    index = read_index(out)
    tape = pd.read_parquet(out / "chain.parquet")
    surface = pd.read_parquet(out / "iv_surface.parquet")
    dates = pd.DatetimeIndex(sorted(tape.trade_date.unique()))
    weeks = calendar(dates)
    features = daily_features(tape, surface, index)
    weeks = weeks.merge(features, left_on="date", right_index=True, validate="one_to_one")
    weeks["last_index"] = weeks.date.map(index.close)
    weeks["index_r"] = np.log(weeks.exit.map(index.open) / weeks.entry.map(index.open))
    open_ret = np.log(index.open).diff().pow(2)
    weeks["index_var"] = [252 * open_ret.loc[(open_ret.index > entry) & (open_ret.index <= exit_)].mean()
                          for entry, exit_ in zip(weeks.entry, weeks.exit)]
    prior_exit = weeks.exit.map(pd.Series(dates[:-1], index=dates[1:]))
    weeks["iv_future"] = prior_exit.map(features.iv30) - weeks.iv30
    weeks["skew_future"] = prior_exit.map(features.skew30) - weeks.skew30
    open_ = tape.pivot(index="trade_date", columns="symbol", values="open")
    settle = tape.pivot(index="trade_date", columns="symbol", values="settlement")
    grouped = tape.groupby("trade_date")
    records, ledger = [], []
    for week in weeks.itertuples():
        templates = candidates(grouped.get_group(week.date), week.date)
        for template in TEMPLATES:
            for scenario, (fee, ticks) in COSTS.items():
                key = dict(date=week.date, scenario=scenario, template=template)
                if template not in templates:
                    records.append(dict(**key, status="no_candidate", pnl=0., gross=0., cost=0., lots=0))
                    continue
                row, legs = trade(templates[template], week, open_, settle, index, dates, fee, ticks)
                records.append(dict(**key, **row))
                ledger.extend(dict(scenario=scenario, template=template, **leg) for leg in legs)
    weeks.to_parquet(out / "weeks.parquet", index=False)
    trades = pd.DataFrame(records)
    trades.to_parquet(out / "trade_templates.parquet", index=False)
    pd.DataFrame(ledger).to_parquet(out / "leg_cash_flows.parquet", index=False)
    print(trades.groupby(["scenario", "status"]).size().to_string(), flush=True)
    book = pd.read_parquet(BOOK, filters=[("arm", "=", "B0_direct"), ("book", "=", "L20"),
                                         ("trade_bps", "=", 10)])
    book = book[book.phase.eq("test")][["entry_at", "exit_at", "net", "missing", "exit_blocked_or_absent"]]
    for side in ("entry", "exit"):
        book[side] = book.pop(f"{side}_at").dt.tz_localize(None).dt.normalize()
    book.to_parquet(out / "stock_book.parquet", index=False)
    fixed_returns = {}
    for (scenario, template), group in trades.groupby(["scenario", "template"]):
        options = group.set_index("date")
        fixed_returns[scenario, template] = replay(weeks, options, np.full(len(weeks), template))
    fixed_returns = pd.concat(fixed_returns, names=["scenario", "policy"])
    fixed_returns.to_parquet(out / "fixed_weekly.parquet")
    summarize(fixed_returns.reset_index()).to_csv(out / "fixed_metrics.csv", index=False)


def replay(weeks, options, actions):
    """Settle scheduled exits and carry delayed exits into the next weekly NAV."""
    nav, busy, pending = CAPITAL, pd.NaT, 0.
    phase = None
    detail = []
    for row, action in zip(weeks.itertuples(), actions):
        if phase != row.phase:
            if pending:
                raise ValueError("delayed carry through phase boundary")
            nav, busy, phase = CAPITAL, pd.NaT, row.phase
        prior = nav
        cash = cost = premium = turnover = 0.
        status = "cash"
        if np.isfinite(pending) and pending != 0 and (pd.isna(row.exit) or busy <= row.exit):
            cash, pending = pending, 0.
        trade_row = options.get((row.date, action)) if isinstance(options, dict) else options.loc[row.date]
        if row.mature and action != "cash" and trade_row is not None:
            status = trade_row.status
            if pd.notna(busy) and row.entry < busy:
                status = "prior_exit_pending"
            elif (trade_row.lots and trade_row.entry_debit <= .03 * nav and
                  trade_row.entry_debit + trade_row.initial_margin <= .2 * nav):
                if not np.isfinite(trade_row.marked_pnl):
                    raise ValueError(f"missing portfolio mark on {row.date}")
                cash += trade_row.marked_pnl
                busy = trade_row.actual_exit
                pending = trade_row.pnl - trade_row.marked_pnl
                cost = trade_row.cost
                premium = trade_row.entry_debit
                turnover = (trade_row.entry_debit + abs(trade_row.exit_cash)) / prior
            elif trade_row.lots:
                status = "portfolio_cash_limit"
        nav += cash
        detail.append(dict(date=row.date, phase=row.phase, mature=row.mature, nav=nav, net=cash / prior,
                           option_net=cash / prior, cost=cost, premium=premium, turnover=turnover,
                           status=status, action=action))
    return pd.DataFrame(detail)


def es(returns, fraction=.05):
    values = np.sort(np.asarray(returns))
    return -float(values[:max(1, int(np.ceil(fraction * len(values))))].mean())


def summarize(frame):
    rows = []
    for year in [None, *sorted(frame.date.dt.year.unique())]:
        source = frame[frame.mature & frame.net.notna()]
        if year is not None:
            source = source[source.date.dt.year.eq(year)]
        for keys, group in source.groupby(["phase", "scenario", "policy"], sort=False):
            rows.append(dict(zip(["phase", "scenario", "policy"], keys), year=year or "all",
                             weeks=len(group), weekly_mean=group.net.mean(), es95=es(group.net),
                             traded=int(group.premium.gt(0).sum()), cost=group.cost.sum(),
                             premium=group.premium.sum(), turnover=group.turnover.sum(),
                             **performance(group.net)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["data", "fixed", "fit"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    if args.stage == "data":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "index_sina.parquet").is_file():
            fetch_index(out)
        prepare(ROOT, out, read_index(out))
        products = ["chain", "contracts", "expiry_checks", "iv_points", "iv_surface", "index_sina"]
        paths = [ROOT / "data/ashare_v2/manifests" / f"{RELEASE}.json", out / "index_sina_response.js",
                 *(out / f"{product}.parquet" for product in products)]
        write_json(out / "data_manifest.json", dict(index_source=INDEX_URL,
                   release=RELEASE, files={str(path): sha256(path) for path in paths}))
    elif args.stage == "fixed":
        fixed(out)
    else:
        from io_weekly_fit import fit
        fit(out)


if __name__ == "__main__":
    main()
