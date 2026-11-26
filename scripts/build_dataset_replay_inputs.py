"""Build a frozen raw execution proxy tape and prior-only short eligibility."""
import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .eval_weekly_architecture import attach_short_eligibility, read_short_snapshots
    from .replay_dataset_ledger import CALENDAR, HFQ, RAW, raw_quotes, _sha
else:
    from eval_weekly_architecture import attach_short_eligibility, read_short_snapshots
    from replay_dataset_ledger import CALENDAR, HFQ, RAW, raw_quotes, _sha


def execution_tape(raw, adjusted, calendar, cutoff):
    raw = raw.loc[raw.date.lt(cutoff)].copy()
    adjusted = adjusted.loc[adjusted.date.lt(cutoff)].copy()
    if raw.duplicated(["date", "symbol"]).any() or adjusted.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol in market data")
    quotes = raw_quotes(raw, adjusted, calendar, action_proxy=True)
    fields = ["date", "symbol", "open", "close", "can_buy", "can_sell", "action_unresolved"]
    values = quotes[fields].merge(raw[["date", "symbol", "volume"]], on=["date", "symbol"], validate="one_to_one")
    values["previous_close"] = values.groupby("symbol").close.shift()
    values["open_available_at"] = values.date + pd.Timedelta(hours=18)
    return values


def eligibility(keys, snapshots):
    out = attach_short_eligibility(keys, snapshots)
    out["venue"] = out.symbol.str.rsplit(".", n=1).str[-1].replace("SS", "SH")
    if not out.loc[out.short_snapshot.notna(), "short_snapshot"].lt(
        out.loc[out.short_snapshot.notna(), "date"]
    ).all():
        raise AssertionError("short snapshot leaks decision date")
    out["eligibility_known"] = out.short_snapshot.notna()
    out["actual_locate_verified"] = False
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", required=True, help="Exclusive date bound used to freeze replay inputs")
    parser.add_argument("--from", dest="start", default="2018-01-01")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cutoff, start = pd.Timestamp(args.cutoff), pd.Timestamp(args.start)
    if cutoff <= start:
        raise ValueError("cutoff must be after start")
    panel = pd.read_parquet(args.snapshot / "weekly.parquet", columns=["date", "symbol"])
    panel["date"] = pd.to_datetime(panel.date)
    keys = panel[panel.date.ge(start) & panel.date.lt(cutoff)]
    if keys.empty or keys.duplicated(["date", "symbol"]).any():
        raise ValueError("empty or duplicate decision keys")
    venues = read_short_snapshots(cutoff)
    short = eligibility(keys, venues)
    cover = short.groupby(["date", "venue"]).agg(
        eligibility_known=("eligibility_known", "all"), eligible=("short_ok", "sum")
    ).reset_index()
    market = pd.DatetimeIndex(pd.read_parquet(CALENDAR, columns=["trade_date"]).trade_date)
    filters = [("date", "<", cutoff)]
    universe = set(keys.symbol.unique())
    columns = ["date", "symbol", "open", "close"]
    raw = pd.read_parquet(RAW, columns=[*columns, "volume"], filters=filters)
    adjusted = pd.read_parquet(HFQ, columns=columns, filters=filters)
    tape = execution_tape(raw[raw.symbol.isin(universe)], adjusted[adjusted.symbol.isin(universe)], market, cutoff)
    tape = tape.loc[tape.date.ge(start - pd.Timedelta(days=90))]
    tmp = args.out.with_name(args.out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    tape.to_parquet(tmp / "raw_open.parquet", index=False)
    short.to_parquet(tmp / "eligibility.parquet", index=False)
    cover.to_parquet(tmp / "eligibility_coverage.parquet", index=False)
    inputs = [RAW, HFQ, CALENDAR, args.snapshot / "weekly.parquet"]
    inputs += sorted(Path("data/margin_eligibility").glob("*Q*.json"))
    inputs += sorted(Path("data/margin_eligibility_sse_short").glob("*Q*.json"))
    metadata = dict(
        evidence_level="execution_proxy", cutoff_exclusive=str(cutoff.date()), actual_locates=0,
        raw_tape_rows=len(tape), eligibility_rows=len(short), symbols=len(universe),
        first_trade=str(tape.date.min().date()), last_trade=str(tape.date.max().date()),
        trade_limit_basis="previous observed raw close, approximate board band; ST/IPO/ex-rights not verified",
        eligibility_basis="latest strictly earlier recorded venue proxy; no broker locate or size",
        input_sha256={str(p): _sha(p) for p in inputs},
    )
    (tmp / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tmp.rename(args.out)
    print({k: v for k, v in metadata.items() if k != "input_sha256"})


if __name__ == "__main__":
    main()
