"""Make weekly sequences and tradable IO structures from the frozen chain."""

import numpy as np
import pandas as pd

from io_weekly_data import MULTIPLIER
from run_io_weekly import COSTS, TEMPLATES, read_index, trade

DAYS = (21, 30, 60, 90)
MONEYNESS = np.array([-.05, -.025, 0., .025, .05])
FAMILIES = tuple(TEMPLATES)
VARIANTS = {"bull": ((55, 0.), (30, .025), (55, .025)),
            "bear": ((55, 0.), (30, -.025), (55, -.025)),
            "straddle": ((55, 0.),),
            "protect": ((55, 0.), (30, -.025), (55, -.025))}
NAMES = FAMILIES + tuple(f"{family}_{days}_{offset:+.3f}"
                         for family, variants in VARIANTS.items() for days, offset in variants)


def chain_grid(points, dates):
    """Interpolate only within supported strikes and maturities in total variance."""
    lattice = np.full((len(dates), len(DAYS), len(MONEYNESS)), np.nan)
    close = points[points.source.eq("close") & points.iv.notna()]
    dates_idx = {date: i for i, date in enumerate(dates)}
    for day, daily in close.groupby("trade_date"):
        observed = []
        for expiry, group in daily.groupby("expiry"):
            age = (expiry - day).days
            group = group.sort_values("strike_ratio")
            strikes = np.log(group.strike_ratio)
            observed.append((age, np.interp(MONEYNESS, strikes, group.iv.pow(2) * age / 365,
                                           left=np.nan, right=np.nan)))
        ages, variance = zip(*observed)
        variance = np.stack(variance)
        for i, _ in enumerate(MONEYNESS):
            valid = np.isfinite(variance[:, i])
            if valid.any():
                term = np.interp(DAYS, np.array(ages)[valid], variance[:, i][valid],
                                 left=np.nan, right=np.nan)
                lattice[dates_idx[day], :, i] = np.sqrt(term * 365 / DAYS)
    return lattice.reshape(len(dates), -1)


def surface_samples(weeks, dates, lattice):
    positions = dates.get_indexer(weeks.date)
    exits = dates.get_indexer(weeks.exit)
    windows = np.full((len(positions), 20, lattice.shape[1]), np.nan)
    for i, pos in enumerate(positions):
        obs = lattice[max(0, pos - 19):pos + 1]
        windows[i, -len(obs):] = obs
    target = np.full(windows[:, -1].shape, np.nan)
    valid = exits > 0
    target[valid] = lattice[exits[valid] - 1] - windows[valid, -1]
    return windows, target


def variant_legs(chain, date, family, tenor, offset):
    remaining = (chain.expiry - date).dt.days
    limits = (21, 45) if tenor == 30 else (40, 75)
    good = chain[remaining.between(*limits) & chain.forward.notna() & chain.open.gt(0) &
                 chain.volume_contracts.ge(10) & chain.settlement.gt(0)]
    if good.empty:
        return []
    expiry = min(good.expiry.unique(), key=lambda d: (abs((d - date).days - tenor), d))
    good = good[good.expiry.eq(expiry)]
    result = []
    for side, wing, sign in TEMPLATES[family]:
        pool = good[good.call_put.eq(side)]
        if sign < 0 and result:
            pool = pool[(pool.strike - result[0][2]) * np.sign(wing) > 0]
        if pool.empty:
            return []
        forward = float(good.forward.iloc[0])
        aim = forward * (1 + (offset if sign > 0 else wing))
        p = pool.assign(distance=(pool.strike - aim).abs()).sort_values(["distance", "strike"]).iloc[0]
        result.append((p.symbol, sign, float(p.strike), side, float(p.settlement), float(p.delta), expiry))
    if family == "straddle" and result[0][2] != result[1][2]:
        return []
    return result


def candidate_data(parent, out, weeks, chain, dates):
    fixed = pd.read_parquet(parent / "trade_templates.parquet")
    assert not fixed.duplicated(["date", "scenario", "template"]).any()
    details = fixed.copy()
    rows, leg_rows = [], []
    spot = read_index(parent)
    open_ = chain.pivot(index="trade_date", columns="symbol", values="open")
    settle = chain.pivot(index="trade_date", columns="symbol", values="settlement")
    grouped = chain.groupby("trade_date")
    for week in weeks.itertuples():
        market = grouped.get_group(week.date)
        seen = {name: {str(sym)} for name, sym in zip(
            fixed.loc[fixed.date.eq(week.date) & fixed.scenario.eq("base"), "template"],
            fixed.loc[fixed.date.eq(week.date) & fixed.scenario.eq("base"), "symbols"])}
        for family, variants in VARIANTS.items():
            for tenor, offset in variants:
                name = f"{family}_{tenor}_{offset:+.3f}"
                legs = variant_legs(market, week.date, family, tenor, offset)
                symbols = "|".join(leg[0] for leg in legs)
                unique = legs and symbols not in seen[family]
                if unique:
                    seen[family].add(symbols)
                for scenario, (fee, ticks) in COSTS.items():
                    identity = dict(date=week.date, scenario=scenario, template=name)
                    if not unique:
                        rows.append(dict(**identity, status="no_candidate", lots=0))
                        continue
                    row, ledger = trade(legs, week, open_, settle, spot, dates, fee, ticks)
                    rows.append(dict(**identity, **row))
                    leg_rows.extend(dict(**identity, **{k: v for k, v in leg.items() if k != "date"})
                                    for leg in ledger)
    details = pd.concat([details, pd.DataFrame(rows)], ignore_index=True)
    details.to_parquet(out / "candidates.parquet", index=False)
    pd.DataFrame(leg_rows).to_parquet(out / "expanded_leg_cash_flows.parquet", index=False)
    return details


def features_and_pnl(weeks, chain, candidates):
    candles = chain.set_index(["trade_date", "symbol"])
    source = candidates[candidates.scenario.eq("base")].set_index(["date", "template"])
    x = np.zeros((len(weeks), len(NAMES), len(FAMILIES) + 4))
    x[:, :, len(FAMILIES):] = np.nan
    gross = np.full(x.shape[:2], np.nan)
    for week in weeks.itertuples():
        for j, name in enumerate(NAMES):
            family = name.split("_")[0]
            x[week.Index, j, FAMILIES.index(family)] = 1
            row = source.loc[(week.date, name)]
            if not isinstance(row.symbols, str):
                continue
            first, *others = row.symbols.split("|")
            leg = candles.loc[(week.date, first)]
            wing = candles.loc[(week.date, others[0])].strike if others else leg.strike
            denom = week.last_index * MULTIPLIER
            x[week.Index, j, len(FAMILIES):] = [(leg.expiry - week.date).days / 90,
                                                 np.log(leg.strike / leg.forward),
                                                 np.log(wing / leg.forward), row.signal_debit / denom]
            if row.lots:
                gross[week.Index, j] = row.gross / denom
    return x, gross
