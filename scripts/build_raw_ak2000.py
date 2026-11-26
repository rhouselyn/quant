"""Export akshare hfq daily bars as per-symbol parquet for the prepare script.

Prices = sina hfq (backward-adjusted, factor anchored at listing; append-only,
history is never rewritten by later dividends).  Volume/amount = raw
(unadjusted), same convention as the legacy raw_2004 cache.

Run:  python scripts/build_raw_ak2000.py [--cutoff 2026-10-23]
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/sw_file_20/raw_ak2000"
CUTOFF = pd.Timestamp("2026-10-23")
DAILY = ROOT / "data/akshare_580_daily"


def export(raw_path, hfq_path, out, cutoff):
    out.mkdir(parents=True, exist_ok=True)
    hfq = pd.read_parquet(hfq_path)
    hfq["date"] = pd.to_datetime(hfq["date"])
    raw = pd.read_parquet(raw_path, columns=["date", "symbol", "volume", "amount"])
    raw["date"] = pd.to_datetime(raw["date"])
    hfq = hfq[hfq["date"] <= cutoff].merge(raw, on=["date", "symbol"],
                                           how="left", suffixes=("", "_r"))
    for c in ("volume", "amount"):
        hfq[c] = hfq[f"{c}_r"].fillna(hfq[c])
        hfq = hfq.drop(columns=[f"{c}_r"])
    n = 0
    for sym, g in hfq.groupby("symbol"):
        g = g.sort_values("date")[["date", "symbol", "open", "high", "low",
                                   "close", "volume", "amount"]]
        g.to_parquet(out / f"{sym}.parquet", index=False)
        n += 1
    print(f"wrote {n} symbol files to {out}, rows={len(hfq)}, "
          f"range {hfq['date'].min().date()}..{hfq['date'].max().date()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=pd.Timestamp, default=CUTOFF)
    ap.add_argument("--raw", type=Path, default=DAILY / "daily_raw/daily.parquet")
    ap.add_argument("--hfq", type=Path, default=DAILY / "daily_hfq/daily.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    export(args.raw, args.hfq, args.out, args.cutoff)


if __name__ == "__main__":
    main()
