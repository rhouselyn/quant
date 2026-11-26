"""Bridge frozen v4 ranks to the raw-price ledger, with explicit evidence grades."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_mvp.dataset_ledger import replay
from eval_weekly_architecture import attach_short_eligibility, evaluation_dates, pick_targets, read_short_snapshots, replay_dates
from followup_replay_baselines import RUNS, V4_BORROW, cs_win3_scores, scores


RAW = ROOT / "data/akshare_580_daily/daily_raw/daily.parquet"
HFQ = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
CALENDAR = ROOT / "data/ashare_v2/calendar/sina_trade_dates.parquet"


def raw_quotes(raw, hfq, sessions, *, action_proxy, action_diagnostic="cent_rounding"):
    trades = raw[raw.date.isin(sessions) & raw.volume.gt(0) & raw.open.gt(0) & raw.close.gt(0)].copy()
    trades = trades.sort_values(["symbol", "date"])
    previous = trades.groupby("symbol").close.shift()
    code = trades.symbol.str.split(".").str[0]
    # shortcut: ST/IPO historical reference prices are incomplete in this cache; use verified limits when available.
    band = np.select(
        [trades.symbol.str.endswith(".BJ"),
         code.str.startswith("688"),
         code.str.startswith(("300", "301")) & trades.date.ge("2020-08-24")],
        [.298, .198, .198], default=.098,
    )
    gap = trades.open / previous - 1
    trades["can_buy"] = gap < band
    trades["can_sell"] = gap > -band
    trades["lot"] = np.where(code.str.startswith("688"), 1, 100)
    trades["min_qty"] = np.where(code.str.startswith("688"), 200, 100)
    trades["borrow_available"] = 0
    keys = pd.MultiIndex.from_frame(trades[["date", "symbol"]])
    aligned = hfq.set_index(["date", "symbol"]).reindex(keys)
    adj_close = pd.Series(aligned.close.to_numpy(), index=trades.index)
    if action_diagnostic == "fixed_5bp":
        factor = np.log((adj_close / trades.close).where(adj_close > 0))
        trades["action_unresolved"] = factor.groupby(trades.symbol).diff().abs().gt(.0005)
    else:
        # Distinguish adjustment jumps from both prices' cent rounding.
        adj_open = pd.Series(aligned.open.to_numpy(), index=trades.index).where(lambda x: x > 0)
        adj_previous = adj_close.where(adj_close > 0).groupby(trades.symbol).shift()
        log_adjustment = np.log((adj_open / adj_previous) / (trades.open / previous))
        rounding = .005 * (1 / trades.open + 1 / previous + 1 / adj_open + 1 / adj_previous)
        trades["action_unresolved"] = log_adjustment.abs().gt(np.maximum(rounding * 1.1, .0005))
    trades["allow_unresolved_proxy"] = action_proxy
    return trades[["date", "symbol", "open", "close", "can_buy", "can_sell", "lot", "min_qty",
                   "borrow_available", "action_unresolved", "allow_unresolved_proxy"]]


def v4_targets(phase):
    directory = RUNS / "dev_data" if phase == "validation" else ROOT / "data/sw_580_observed_features_2000_fri_path30"
    panel = pd.read_parquet(directory / "weekly.parquet", columns=["date", "symbol", "amount"])
    panel["date"] = pd.to_datetime(panel.date)
    dates = replay_dates(evaluation_dates(directory))
    if phase == "history":
        dates = dates[dates >= pd.Timestamp("2021-01-08")]
    book = attach_short_eligibility(
        panel[panel.date.isin(dates)], read_short_snapshots(panel.date.max() + pd.Timedelta(days=1))
    )
    ends = book.symbol.str.rsplit(".", n=1).str[-1]
    covered = book.short_snapshot.notna()
    both = set(book.loc[covered & ends.eq("SS"), "date"]) & set(book.loc[covered & ends.eq("SZ"), "date"])
    joint_dates = dates[dates.isin(both) & (dates.year == 2020)] if phase == "validation" else dates
    if joint_dates.empty:
        raise ValueError(f"no two-exchange reference dates for {phase}")
    for model, name in ((scores(phase, "B0"), "score_long"), (cs_win3_scores(phase), "score_short")):
        book = book.merge(model.rename(columns={"score": name}), on=["date", "symbol"], how="left", validate="one_to_one")
    records = {}
    for date, group in book.groupby("date"):
        for name, spec in (
            ("long", (20, 0, 1., 0.)), ("short", (0, 10, 0., 1.)),
            ("joint", (20, 10, .5, .5)), ("long_cash", (20, 0, .5, 0.)),
        ):
            if name != "long" and date not in joint_dates:
                continue
            selected = pick_targets(group, *spec)
            # Explicit zero target resets the old basket even if this week's short pool is empty.
            records.setdefault(name, []).extend(
                dict(date=date, symbol=symbol, weight=side * weight) for (side, symbol), weight in selected.items()
            )
            if not selected:
                records[name].append(dict(date=date, symbol=group.symbol.iloc[0], weight=0.))
    return {name: pd.DataFrame(rows) for name, rows in records.items()}


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["validation", "history"], required=True)
    parser.add_argument("--calendar", type=Path, default=CALENDAR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cost", type=float, nargs="+", default=[10., 30.])
    parser.add_argument("--capital", type=float, default=1e6)
    parser.add_argument("--borrow", type=float, default=V4_BORROW,
                        help="annual borrow-fee scenario as a fraction")
    parser.add_argument("--action-diagnostic", choices=["cent_rounding", "fixed_5bp"], default="cent_rounding")
    parser.add_argument("--actions", type=Path, help="Issuer-verified cash actions for a partial coverage comparison")
    parser.add_argument("--book", choices=["long", "short", "joint", "long_cash"])
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    decision_books = v4_targets(args.phase)
    if args.book:
        decision_books = {args.book: decision_books[args.book]}
    first = min(f.date.min() for f in decision_books.values()) - pd.Timedelta(days=90)
    last = max(f.date.max() for f in decision_books.values()) + pd.Timedelta(days=21)
    sessions = pd.DatetimeIndex(pd.read_parquet(args.calendar).trade_date)
    sessions = sessions[(sessions >= first) & (sessions <= last)]
    filters = [("date", ">=", first), ("date", "<=", last)]
    raw = pd.read_parquet(RAW, filters=filters, columns=["date", "symbol", "open", "close", "volume"])
    hfq = pd.read_parquet(HFQ, filters=filters, columns=["date", "symbol", "open", "close"])
    quotes = raw_quotes(raw, hfq, sessions, action_proxy=True, action_diagnostic=args.action_diagnostic)
    quotes["open_available_at"] = quotes.date + pd.Timedelta(hours=18)
    actions = None
    if args.actions:
        actions = pd.read_parquet(args.actions)
        if (not actions.kind.eq("cash").all() or not actions.evidence_level.eq("issuer_notice").all()
                or not actions.available_at.lt(actions.date + pd.Timedelta(hours=9, minutes=30)).all()):
            raise ValueError("partial replay requires issuer-verified cash actions available before the effective open")
        actions = actions[actions.date.isin(sessions)].copy()
        events = pd.MultiIndex.from_frame(actions[["date", "symbol"]])
        quotes.loc[pd.MultiIndex.from_frame(quotes[["date", "symbol"]]).isin(events), "action_unresolved"] = False
    tmp = args.out.with_name(args.out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    all_weekly, all_daily, all_orders, all_positions = [], [], [], []
    coverage = []
    for cost in args.cost:
        for book, decisions in decision_books.items():
            scenarios = ["no_locate", "eligibility_proxy"] if book in ("short", "joint") else ["no_locate"]
            symbols = decisions.symbol.unique()
            subset = quotes[quotes.symbol.isin(symbols)].copy()
            for scenario in scenarios:
                if scenario == "eligibility_proxy":
                    # Deliberate sensitivity: legacy eligibility stands in for a locate only in this scenario.
                    subset["borrow_available"] = 1e12
                result = replay(sessions, subset, decisions, actions=actions, fee_bps=cost, annual_borrow=args.borrow,
                                short_margin=0., capital=args.capital)
                key = dict(book=book, scenario=scenario, cost_bps=cost)
                for target, field in ((all_weekly, "weekly"), (all_daily, "daily_nav"),
                                      (all_orders, "trade_events"), (all_positions, "positions")):
                    target.append(result[field].assign(**key))
                coverage.append(dict(**key, **result["quality"]))
                print(f"{args.phase} {book} {scenario} {cost:g} bp: {len(result['weekly'])} weeks", flush=True)
    for name, frames in (("weekly", all_weekly), ("daily_nav", all_daily), ("trade_events", all_orders),
                         ("positions", all_positions)):
        pd.concat(frames, ignore_index=True).to_parquet(tmp / f"{name}.parquet", index=False)
    pd.concat([f.assign(book=k) for k, f in decision_books.items()], ignore_index=True).to_parquet(
        tmp / "intentions.parquet", index=False
    )
    (tmp / "manifest.json").write_text(json.dumps(dict(
        phase=args.phase, evidence_level="execution_proxy", decision_source="frozen_v4",
        capital=args.capital, annual_borrow=args.borrow, fee_bps=args.cost, short_margin=0.,
        action_diagnostic=args.action_diagnostic,
        issuer_action_sha256=_sha(args.actions) if args.actions else None,
        issuer_action_rows=len(actions) if actions is not None else 0,
        raw_quotes_sha256=_sha(RAW), hfq_detection_sha256=_sha(HFQ),
        calendar_sha256=_sha(args.calendar), coverage=coverage, strict_gate=False,
        limitations=[
            "Corporate action coverage is incomplete. Only supplied issuer-confirmed gross cash amounts are posted.",
            "Auction fills use daily proxies and approximate price limits; ST/IPO regime not verified.",
            "No actual broker locates. Eligibility-proxy runs grant hypothetical stock availability.",
            "Trading charge is a fixed sensitivity fee; no time-varying taxes or market impact.",
            "Sina calendar and historical records are reconstructions; no historical capture proof.",
        ],
    ), indent=2), encoding="utf-8")
    tmp.rename(args.out)


if __name__ == "__main__":
    main()
