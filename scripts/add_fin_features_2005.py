"""Add PIT fundamental features (fin_npgr, fin_ocfy, fin_bp) to a weekly cache.

Same construction as scripts/fundflow_incremental_probe.py build_fin_panel:
statutory disclosure windows (no lookahead; EM ann_date is unreliable),
feature = latest report with avail_date <= Friday.
  fin_npgr = np_yoy            (net-profit growth, %)
  fin_ocfy = ocfps / close_raw (operating cash flow per share / unadjusted close)
  fin_bp   = bps   / close_raw (book value per share   / unadjusted close)

close_raw comes from the same raw daily source the cache was built from
(raw_2004 per-symbol parquet 'close' at each Friday).

Run:  python scripts/add_fin_features_2005.py <cache_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
YJBB = ROOT / "data/akshare_580_daily/fin_indicators/yjbb_raw.parquet"
RAW_2004 = ROOT / "data/sw_file_20/raw_2004"
LAG = {3: 30, 6: 62, 9: 31, 12: 120}  # statutory disclosure deadline days


def main(cache_dir: str) -> None:
    cache = Path(cache_dir)
    wk = pd.read_parquet(cache / "weekly.parquet")
    wk["date"] = pd.to_datetime(wk["date"])
    print(f"cache: {len(wk)} rows, {wk['date'].min().date()}..{wk['date'].max().date()}")

    # unadjusted Friday close per (symbol, date) from the canonical raw source
    closes = []
    for sym in wk["symbol"].unique():
        p = RAW_2004 / f"{sym}.parquet"
        d = pd.read_parquet(p, columns=["date", "close"])
        d["date"] = pd.to_datetime(d["date"])
        closes.append(d.assign(symbol=sym))
    close_raw = pd.concat(closes)
    wk = wk.merge(close_raw.rename(columns={"close": "close_raw"}), on=["symbol", "date"], how="left")
    print(f"close_raw coverage: {wk['close_raw'].notna().mean():.4f}")

    yj = pd.read_parquet(YJBB)
    yj["avail_date"] = yj["report_date"] + pd.to_timedelta(
        yj["report_date"].dt.month.map(LAG), unit="D")
    yj = yj.dropna(subset=["np_yoy", "ocfps", "bps"], how="all")
    yj = yj.sort_values(["symbol", "report_date", "avail_date"]).drop_duplicates(
        subset=["symbol", "report_date"], keep="last")

    flat = wk[["date", "symbol", "close_raw"]].copy()
    flat["code"] = flat["symbol"].str.split(".").str[0]
    flat = flat.rename(columns={"symbol": "symbol_full"}).sort_values(["date", "symbol_full"])
    merged = pd.merge_asof(
        flat, yj.sort_values(["avail_date", "symbol"]),
        left_on="date", right_on="avail_date", left_by="code", right_by="symbol",
        direction="backward",
    ).set_index(["date", "symbol_full"])
    feats = pd.DataFrame(index=merged.index)
    feats["fin_npgr"] = merged["np_yoy"].to_numpy()
    feats["fin_ocfy"] = merged["ocfps"].to_numpy() / merged["close_raw"].to_numpy()
    feats["fin_bp"] = merged["bps"].to_numpy() / merged["close_raw"].to_numpy()
    feats = feats.replace([np.inf, -np.inf], np.nan).reset_index().rename(columns={"symbol_full": "symbol"})

    for c in ("fin_npgr", "fin_ocfy", "fin_bp"):
        if c in wk.columns:
            wk = wk.drop(columns=c)
    wk = wk.merge(feats, on=["date", "symbol"], how="left")
    cov = wk[["fin_npgr", "fin_ocfy", "fin_bp"]].notna().mean().round(3)
    print("coverage:", cov.to_dict())
    wk.to_parquet(cache / "weekly.parquet", index=False)
    print(f"saved {cache / 'weekly.parquet'} with fin columns")


if __name__ == "__main__":
    main(sys.argv[1])
