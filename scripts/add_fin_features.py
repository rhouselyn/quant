"""Add PIT fundamental features (fin_npgr, fin_ocfy, fin_bp) to a weekly cache.

Same PIT rule as scripts/fundflow_incremental_probe.py: statutory disclosure
windows (no lookahead; EM ann_date is unreliable).
  fin_npgr = np_yoy            (net-profit growth, %)
  fin_ocfy = ocfps / close_raw (operating cash flow per share / unadjusted close)
  fin_bp   = bps   / close_raw (book value per share   / unadjusted close)

close_raw = akshare unadjusted close at each Friday (the cache itself holds
hfq-adjusted prices, which must NOT be used as the denominator).

Missing fin values (pre-2005 disclosures, suspension weeks) are filled with the
per-feature TRAIN-window median so the three ablation arms share identical
sample availability; after the engine's z-score a constant is neutral.

Run:  python scripts/add_fin_features.py <cache_dir> <train_end_date>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
YJBB = ROOT / "data/akshare_580_daily/fin_indicators/yjbb_raw.parquet"
AK_RAW = ROOT / "data/akshare_580_daily/daily_raw/daily.parquet"
LAG = {3: 30, 6: 62, 9: 31, 12: 120}  # statutory disclosure deadline days


def main(cache_dir: str, train_end_date: str) -> None:
    cache = Path(cache_dir)
    wk = pd.read_parquet(cache / "weekly.parquet")
    wk["date"] = pd.to_datetime(wk["date"])
    wk = wk.drop(columns=[c for c in ("close_raw", "fin_npgr", "fin_ocfy", "fin_bp")
                          if c in wk.columns])
    print(f"cache: {len(wk)} rows, {wk['date'].min().date()}..{wk['date'].max().date()}")

    raw = pd.read_parquet(AK_RAW, columns=["date", "symbol", "close"])
    raw["date"] = pd.to_datetime(raw["date"])
    # map each raw bar to its week's Friday label, then take the week's LAST
    # close: holiday-shortened weeks (label Friday has no bar) still get the
    # week's real last trading-day close instead of a NaN.
    raw["wk_fri"] = raw["date"] + pd.to_timedelta((4 - raw["date"].dt.weekday) % 7, unit="D")
    raw = raw.sort_values("date").groupby(["symbol", "wk_fri"], as_index=False)["close"].last()
    raw = raw.rename(columns={"wk_fri": "date", "close": "close_raw"})
    wk = wk.merge(raw, on=["symbol", "date"], how="left")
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
    feats = feats.replace([np.inf, -np.inf], np.nan).reset_index()
    feats = feats.rename(columns={"symbol_full": "symbol"})

    for c in ("fin_npgr", "fin_ocfy", "fin_bp", "close_raw"):
        if c in wk.columns:
            wk = wk.drop(columns=c)
    wk = wk.merge(feats, on=["date", "symbol"], how="left")

    te = pd.Timestamp(train_end_date)
    train_med = {c: wk.loc[wk["date"] < te, c].median() for c in
                 ("fin_npgr", "fin_ocfy", "fin_bp")}
    print("train medians:", {k: round(v, 4) for k, v in train_med.items()})
    wk[["fin_npgr", "fin_ocfy", "fin_bp"]] = wk[["fin_npgr", "fin_ocfy", "fin_bp"]].fillna(train_med)

    cov = wk[["fin_npgr", "fin_ocfy", "fin_bp"]].notna().mean().round(3)
    print("coverage after fill:", cov.to_dict())
    wk.to_parquet(cache / "weekly.parquet", index=False)
    print(f"saved {cache / 'weekly.parquet'} with fin columns")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
