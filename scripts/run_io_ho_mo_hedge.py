"""Compare IO, HO and MO put overlays on one frozen B0 stock book."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from io_weekly_data import RELEASE, expiry_dates, implied
from io_weekly_fit import hedge, scale
from quant_mvp.dataset_store import load_dataset
from r1111_common import ROOT, sha256, write_json
from run_io_weekly import COSTS, MULTIPLIER, TICK, calendar, candidates, es, read_index, summarize, trade

PARENT = ROOT / "outputs/io_weekly_v1"
OUT = ROOT / "outputs/io_ho_mo_hedge_v1"
INDEX = {"IO": "000300.SH", "HO": "000016.SH", "MO": "000852.SH"}
FEATURES = ["ret5", "ret22", "var5", "var22", "iv", "debit", "delta", "tenor"]


def index_data(product):
    if product == "IO":
        return read_index(PARENT)
    x = pd.read_parquet(OUT / f"{product}_index.parquet")
    x.date = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    return x.set_index("date", verify_integrity=True).sort_index().loc[:"2026-11-18"]


def input_tables():
    archive, _ = load_dataset(ROOT / "data/ashare_v2", "option_daily", release=RELEASE, venues=["CFFEX"])
    archive.trade_date = pd.to_datetime(archive.trade_date)
    counts = archive.groupby("underlying").agg(first=("trade_date", "min"), last=("trade_date", "max"),
                                               days=("trade_date", "nunique"), contracts=("symbol", "nunique"),
                                               rows=("symbol", "size"))
    counts.to_csv(OUT / "coverage.csv")
    days = [pd.DatetimeIndex(archive.loc[archive.underlying.eq(code), "trade_date"].unique())
            for code in INDEX.values()]
    common = days[0].intersection(days[1]).intersection(days[2]).sort_values()
    weeks = calendar(common)
    weeks = weeks[weeks.date.dt.year.ge(2023)].reset_index(drop=True)
    weeks["phase"] = weeks.date.dt.year.map({2023: "train", 2024: "train", 2025: "validation", 2026: "historical"})
    cutoff = pd.to_datetime(weeks.phase.map(dict(train="2025-01-01", validation="2026-01-01", historical="2026-11-19")))
    weeks["mature"] = weeks.exit.lt(cutoff)
    return archive, weeks


def parity_rows(chain):
    good = chain[chain.volume_contracts.ge(10) & chain.open.gt(0) & chain.close.gt(0)]
    x = good.pivot(index=["trade_date", "expiry", "strike"], columns="call_put", values="close").dropna().reset_index()
    x["tau"] = (x.expiry - x.trade_date).dt.days / 365
    x["forward"] = x.strike + (x.C - x.P) * np.exp(.02 * x.tau)
    return x


def product_panel(archive, weeks, product):
    chain = archive.loc[archive.underlying.eq(INDEX[product])].copy()
    idx = index_data(product)
    dates = pd.DatetimeIndex(sorted(chain.trade_date.unique()))
    assert idx.reindex(dates)[["open", "close"]].gt(0).all().all(), product
    months = chain.contract_code.str.extract(r"^[A-Z]+(\d{4})")[0]
    chain["expiry"] = months.map(expiry_dates(months.unique(), dates))
    assert chain.trade_date.le(chain.expiry).all() and not chain.duplicated(["trade_date", "symbol"]).any()
    pairs = parity_rows(chain)
    pairs["distance"] = (pairs.strike / pairs.trade_date.map(idx.close) - 1).abs()
    keys = ["trade_date", "expiry"]
    near = pairs.sort_values("distance").groupby(keys, sort=False).head(7)
    agg = near.groupby(keys).forward.agg(["median", "size"])
    fwd = agg["median"].where(agg["size"].ge(3)).rename("forward")
    chain = chain.join(fwd, on=keys)
    chain["forward"] = chain.forward.where((chain.forward / chain.trade_date.map(idx.close) - 1).abs().le(.1))
    opens = chain.pivot(index="trade_date", columns="symbol", values="open")
    settle = chain.pivot(index="trade_date", columns="symbol", values="settlement")
    by_day = chain.groupby("trade_date")
    panel = weeks.copy()
    panel["last_index"] = panel.date.map(idx.close)
    panel["index_r"] = np.log(panel.exit.map(idx.open) / panel.entry.map(idx.open))
    for days in (5, 22):
        px = np.log(idx.close)
        panel[f"ret{days}"] = panel.date.map(px.diff(days))
        panel[f"var{days}"] = panel.date.map(px.diff().pow(2).rolling(days).mean() * 252)
    records, legs = [], []
    for week in panel.itertuples():
        daily = by_day.get_group(week.date)
        put = candidates(daily, week.date).get("protect")
        for scenario, (fee, ticks) in COSTS.items():
            if put is None:
                row, transactions = dict(status="no_candidate", lots=0, signal_debit=np.nan), []
            else:
                row, transactions = trade(put, week, opens, settle, idx, dates, fee, ticks)
            records.append(dict(date=week.date, scenario=scenario, template="protect", **row))
            legs.extend(dict(product=product, scenario=scenario, **leg) for leg in transactions)
        if put:
            quote = daily.loc[daily.symbol.eq(put[0][0])].iloc[0]
            days = (quote.expiry - week.date).days
            ratio = quote.strike / quote.forward
            normalized = quote.close / (np.exp(-.02 * days / 365) * quote.forward) + 1 - ratio
            panel.loc[week.Index, ["iv", "debit", "delta", "tenor"]] = [
                float(implied(normalized, ratio, days / 365)), quote.settlement / week.last_index,
                quote.delta, days / 90]
    trades = pd.DataFrame(records)
    base = trades[trades.scenario.eq("base")].set_index("date")
    panel["protect"] = panel.date.map(base.gross.where(base.lots.eq(1))) / (panel.last_index * MULTIPLIER)
    return panel, trades, legs


def predict(panels, train, destination, pooled):
    joined = pd.concat([p.loc[train].assign(product=key) for key, p in panels.items()])
    columns = FEATURES + list(INDEX)
    fitted = {}
    for key, panel in panels.items():
        source = joined if pooled else joined[joined["product"].eq(key)]
        y = source[["index_r", "protect"]]
        xin = source.assign(**{n: source["product"].eq(n).astype(float) for n in INDEX})[columns].to_numpy()
        xt = panel.loc[destination, FEATURES].assign(**{n: float(n == key) for n in INDEX})[columns].to_numpy()
        center, width = scale(xin)
        xs = [np.c_[np.nan_to_num(np.clip((x - center) / width, -8, 8)), ~np.isfinite(x)] for x in (xin, xt)]
        fitted[key] = {target: Ridge(alpha=20).fit(xs[0][y[target].notna()], y[target].dropna()).predict(xs[1])
                       for target in y}
    return {key: pd.DataFrame(pred, index=destination) for key, pred in fitted.items()}


def predictions(weeks, panels, pooled):
    train = weeks.phase.eq("train") & weeks.mature
    ids = weeks.index[train]
    errors = {product: [] for product in INDEX}
    for start in range(26, len(ids), 13):
        dest = ids[start:start + 13]
        prefix = train & weeks.exit.lt(weeks.date.at[dest[0]])
        for key, prediction in predict(panels, prefix, dest, pooled).items():
            errors[key].append(panels[key][["index_r", "protect"]].iloc[dest] - prediction)
    errors = {key: pd.concat(parts) for key, parts in errors.items()}
    preds = predict(panels, train, weeks.index, pooled)
    for key, pred in preds.items():
        pred["q50"] = pred.index_r
        pred["q10"] = pred.q50 + errors[key].index_r.quantile(.1)
    return preds, errors


def compare(weekly):
    rng = np.random.default_rng(42)
    result = []
    for (phase, scenario), frame in weekly.groupby(["phase", "scenario"]):
        vals = frame.pivot(index="date", columns="policy", values="net")
        assert vals.notna().all().all()
        n = len(vals)
        starts = rng.integers(n, size=(4000, int(np.ceil(n / 4)), 1))
        draws = ((starts + np.arange(4)) % n).reshape(4000, -1)[:, :n]
        pairs = [(policy, "reserve_cash") for policy in vals if policy not in ("reserve_cash", "stock")]
        pairs += [(f"{p}_joint", f"{p}_solo") for p in INDEX]
        pairs += [(f"{p}_fixed", "IO_fixed") for p in ("HO", "MO")]
        for policy, ref in pairs:
            diff = (vals[policy] - vals[ref]).to_numpy()
            lo, hi = np.quantile(diff[draws].mean(-1), [.025, .975])
            result.append((phase, scenario, policy, ref, n, diff.mean(), lo, hi, es(vals[policy]) - es(vals[ref])))
    return pd.DataFrame(result, columns=["phase", "scenario", "policy", "reference", "weeks", "delta", "lo", "hi", "es_delta"])


def main():
    archive, weeks = input_tables()
    panels, trades, ledger = {}, {}, []
    for product in INDEX:
        panels[product], trades[product], legs = product_panel(archive, weeks, product)
        ledger.extend(legs)
    pd.concat(panels, names=["product", "row"]).to_parquet(OUT / "panel.parquet")
    pd.concat(trades, names=["product", "row"]).to_parquet(OUT / "trades.parquet")
    pd.DataFrame(ledger).to_parquet(OUT / "legs.parquet", index=False)
    fits = {label: predictions(weeks, panels, pooled) for label, pooled in [("solo", False), ("joint", True)]}
    for label, (pred, error) in fits.items():
        pd.concat(pred, names=["product", "row"]).to_parquet(OUT / f"{label}_pred.parquet")
        pd.concat(error, names=["product", "row"]).to_parquet(OUT / f"{label}_oof.parquet")
    book = pd.read_parquet(PARENT / "stock_book.parquet").rename(columns={"net": "stock_net"})
    paths = [Path(__file__), ROOT / "docs/research_20261119_io_ho_mo_hedge_protocol.md",
             ROOT / "data/ashare_v2/manifests" / f"{RELEASE}.json", PARENT / "index_sina.parquet",
             PARENT / "stock_book.parquet", *OUT.glob("*index*"), *OUT.glob("*pred.parquet"), *OUT.glob("*oof.parquet")]
    write_json(OUT / "lock.json", {p.resolve().relative_to(ROOT).as_posix(): sha256(p) for p in paths})
    result = []
    for product, panel in panels.items():
        stock = panel.reset_index(names="model_index").merge(book, on=["entry", "exit"], how="left", validate="one_to_one")
        realized = stock.dropna(subset=["stock_net"]).copy()
        index_r = np.expm1(realized.index_r)
        beta = realized.stock_net.rolling(26, min_periods=20).cov(index_r) / index_r.rolling(26, min_periods=20).var()
        past = realized[["exit"]].assign(beta=beta).rename(columns={"exit": "known"})
        stock = pd.merge_asof(stock, past, left_on="date", right_on="known", allow_exact_matches=False)
        for scenario, (fee, ticks) in COSTS.items():
            tape = {(r.date, "protect"): r for r in trades[product].query("scenario==@scenario").itertuples()}
            for phase in ("validation", "historical"):
                matched = stock[stock.phase.eq(phase) & stock.mature & stock.stock_net.notna()].assign(
                    option_cost=2 * (fee + ticks * TICK * MULTIPLIER))
                controls = {"stock": "stock", "reserve_cash": "cash_reserve"} if product == "IO" else {}
                controls[f"{product}_fixed"] = "fixed"
                for label, mode in controls.items():
                    result.append(hedge(matched, tape, mode=mode).assign(policy=label, scenario=scenario))
                for label, (pred, errors) in fits.items():
                    result.append(hedge(matched, tape, pred[product], errors[product], mode="model").assign(
                        policy=f"{product}_{label}", scenario=scenario))
    weekly = pd.concat(result, ignore_index=True)
    weekly.to_parquet(OUT / "weekly.parquet", index=False)
    summarize(weekly).to_csv(OUT / "metrics.csv", index=False)
    compare(weekly).to_csv(OUT / "paired.csv", index=False)
    print("Common stock overlays and joint/solo training complete.", flush=True)


if __name__ == "__main__":
    main()
