"""Build the IO contract tape and daily implied volatility surface."""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from quant_mvp.dataset_store import load_dataset

RELEASE = "options_exchange_20150209_20261118_cffex_czce_gfex_ine_shfe_r2"
MULTIPLIER = 100
TICK = 0.2
RATE = 0.02
FEATURES = ["ret5", "ret22", "rv1", "rv5", "rv22", "iv30", "iv60", "skew30", "term",
            "iv_change", "put_call_volume"]


def normalized_call(strike, total_vol):
    d1 = -np.log(strike) / total_vol + total_vol / 2
    return ndtr(d1) - strike * ndtr(d1 - total_vol)


def implied(price, strike, years):
    price, strike, years = np.broadcast_arrays(price, strike, years)
    good = (years > 0) & (price > np.maximum(1 - strike, 0) + 1e-8) & (price < 1)
    low, high = np.full(price.shape, 1e-7), np.full(price.shape, 4.)
    for _ in range(32):
        mid = (low + high) / 2
        up = normalized_call(strike, mid) < price
        low, high = np.where(up, mid, low), np.where(up, high, mid)
    return np.divide((low + high) / 2, np.sqrt(np.maximum(years, 1e-9)),
                     out=np.full(price.shape, np.nan), where=good & (high < 3.9999))


def convex_prices(strikes, prices):
    """Lower convex envelope with no-arbitrage boundary points."""
    hull = []
    for strike, price in zip(np.r_[0., strikes, 3.], np.r_[1., prices, 0.]):
        while len(hull) >= 2:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            if (y1 - y0) / (x1 - x0) <= (price - y1) / (strike - x1):
                break
            hull.pop()
        hull.append((strike, price))
    x, y = np.asarray(hull).T
    return np.interp(strikes, x, y)


def expiry_dates(months, sessions):
    result = {}
    for month in months:
        first = pd.Timestamp(year=2000 + int(month[:2]), month=int(month[2:]), day=1)
        friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
        idx = sessions.searchsorted(friday)
        # Contract months beyond the archive have a scheduled, unconfirmed expiry.
        result[month] = sessions[idx] if idx < len(sessions) else friday
    return result


def expiry_checks(tape):
    final = tape[tape.trade_date.eq(tape.expiry)]
    evidence = final[final.settlement.gt(0)].copy()
    evidence["delivery_index"] = evidence.strike + np.where(
        evidence.call_put.eq("C"), evidence.settlement, -evidence.settlement)
    delivery = evidence.groupby("expiry").delivery_index.agg(["median", "min", "max", "size"])
    if len(delivery) != final.expiry.nunique() or (delivery["max"] - delivery["min"]).max() > .021:
        raise ValueError("inconsistent expiry settlement underlying")
    underlying = final.expiry.map(delivery["median"])
    expected = ((underlying - final.strike) * np.where(final.call_put.eq("C"), 1, -1)).clip(lower=0)
    if (expected - final.settlement).abs().max() > .021:
        raise ValueError("expiry payout does not match the archived settlements")
    return delivery.rename(columns={"median": "delivery_index"})


def curve(tape, spot):
    groups, points, slices = [], [], []
    grid = np.exp(np.array([-.05, -.025, 0., .025, .05]))
    for (day, expiry), chain in tape.groupby(["trade_date", "expiry"], sort=True):
        dte = (expiry - day).days
        liquid = chain[chain.volume_contracts.ge(10) & chain.open.gt(0) & chain.close.gt(0)]
        if dte < 5 or not np.isfinite(spot.get(day, np.nan)) or liquid.empty:
            continue
        discount = np.exp(-RATE * dte / 365)
        both = liquid.pivot(index="strike", columns="call_put", values="close").reindex(columns=["C", "P"])
        forwards = (both.index + (both.C - both.P) / discount).dropna()
        if len(forwards) < 3:
            continue
        center = float(spot[day])
        near = forwards.iloc[np.argsort(np.abs(forwards.index.to_numpy() - center))[:7]]
        forward = float(near.median())
        if abs(forward / center - 1) > .1:
            continue
        groups.append((day, expiry, forward, len(near), float(np.median(np.abs(near - forward)))))
        for source in ["close", "settlement"]:
            otm = liquid[(liquid.call_put.eq("C") & liquid.strike.ge(forward)) |
                         (liquid.call_put.eq("P") & liquid.strike.lt(forward))].sort_values("strike")
            strike = otm.strike.to_numpy() / forward
            raw = otm[source].to_numpy() / (discount * forward) + np.maximum(1 - strike, 0)
            good = np.isfinite(raw) & (raw > np.maximum(1 - strike, 0)) & (raw < 1)
            strike, raw = strike[good], raw[good]
            if len(strike) < 4:
                continue
            repaired = convex_prices(strike, raw)
            vol = implied(repaired, strike, dte / 365)
            points.append(pd.DataFrame(dict(trade_date=day, expiry=expiry, source=source,
                                            symbol=otm.symbol.to_numpy()[good], forward=forward,
                                            strike_ratio=strike, raw_call=raw, repaired_call=repaired, iv=vol)))
            if strike[0] <= grid[0] and strike[-1] >= grid[-1]:
                slices.append((day, source, dte, np.interp(grid, strike, repaired)))
    surface = []
    for (day, source), daily in pd.DataFrame(slices, columns=["date", "source", "dte", "calls"]).groupby(
            ["date", "source"]):
        daily = daily.sort_values("dte")
        raw = np.stack(daily.calls)
        calendar = np.maximum.accumulate(raw, axis=0)
        for days in (30, 60):
            if not daily.dte.min() <= days <= daily.dte.max():
                continue
            values = np.array([np.interp(days, daily.dte, calendar[:, i]) for i in range(len(grid))])
            assert (np.diff(values) <= 1e-9).all()
            assert (np.diff(np.diff(values) / np.diff(grid)) >= -1e-9).all()
            for strike, price, iv in zip(np.log(grid), values, implied(values, grid, days / 365)):
                surface.append((day, source, days, strike, price, iv, float(np.max(calendar - raw))))
    return (pd.DataFrame(groups, columns=["trade_date", "expiry", "forward", "parity_pairs", "parity_mad"]),
            pd.concat(points, ignore_index=True),
            pd.DataFrame(surface, columns=["date", "source", "days", "log_moneyness", "call", "iv",
                                           "max_calendar_repair"]))


def prepare(root, out, index):
    tape, manifest = load_dataset(root / "data/ashare_v2", "option_daily", release=RELEASE, venues=["CFFEX"])
    tape = tape.loc[tape.underlying.eq("000300.SH")].copy()
    tape.trade_date = pd.to_datetime(tape.trade_date)
    dates = pd.DatetimeIndex(sorted(tape.trade_date.unique()))
    assert len(dates) == manifest["coverage"]["CFFEX"]["observed_sessions"]
    assert not tape.duplicated(["trade_date", "symbol"]).any()
    assert index.index.is_unique and index.reindex(dates)[["open", "close"]].gt(0).all().all()
    months = tape.symbol.str.extract(r"^IO(\d{4})-")[0]
    assert months.notna().all()
    tape["expiry"] = months.map(expiry_dates(months.unique(), dates))
    assert tape.trade_date.le(tape.expiry).all()
    tape["multiplier"], tape["tick"] = MULTIPLIER, TICK
    delivery = expiry_checks(tape)
    forwards, options, surface = curve(tape, index.close)
    tape = tape.merge(forwards, on=["trade_date", "expiry"], how="left", validate="many_to_one")
    master = tape.groupby("symbol", as_index=False).agg(
        first_observed=("trade_date", "min"), last_observed=("trade_date", "max"), expiry=("expiry", "first"),
        strike=("strike", "first"), call_put=("call_put", "first"))
    master["multiplier"], master["tick"] = MULTIPLIER, TICK
    master["expiry_confirmed"] = master.expiry.isin(delivery.index)
    assert master.loc[master.expiry_confirmed, "last_observed"].equals(
        master.loc[master.expiry_confirmed, "expiry"])
    for name, frame in [("chain", tape), ("contracts", master), ("expiry_checks", delivery.reset_index()),
                        ("iv_points", options), ("iv_surface", surface)]:
        frame.to_parquet(out / f"{name}.parquet", index=False)


def daily_features(tape, surface, index):
    result = pd.DataFrame(index=index.index)
    ret = np.log(index.close).diff()
    for days in (1, 5, 22):
        result[f"rv{days}"] = ret.pow(2).rolling(days).mean() * 252
        if days > 1:
            result[f"ret{days}"] = np.log(index.close).diff(days)
    iv = surface[surface.source.eq("close")].pivot(index="date", columns=["days", "log_moneyness"], values="iv")
    result["iv30"] = iv[30, 0.]
    result["iv60"] = iv[60, 0.]
    near_put = iv[30].columns[np.argmin(np.abs(iv[30].columns + .05))]
    near_call = iv[30].columns[np.argmin(np.abs(iv[30].columns - .05))]
    result["skew30"] = iv[30, near_put] - iv[30, near_call]
    result["term"] = result.iv60 - result.iv30
    result["iv_change"] = result.iv30.diff(5)
    cp = tape.groupby(["trade_date", "call_put"]).volume_contracts.sum().unstack()
    result["put_call_volume"] = np.log((cp.P + 1) / (cp.C + 1))
    return result
