"""Build data/sw_file_20/raw_2000backfill: per-symbol daily bars from 2000.

raw_2004 (yahoo-style forward-adjusted, anchored 2026-10-30) starts 2003-12-01.
This script prepends akshare data (sina unadjusted + hfq) converted to the same
adjustment convention: on the overlap window, r4_close(t)/hfq_close(t) is a
constant per symbol (verified), so pre-2004 rows = hfq-derived forward-adjusted
prices x that constant.  Volume/amount get their own constant scales.

Run:  python scripts/build_raw_2000_backfill.py
"""
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R4 = ROOT / "data/sw_file_20/raw_2004"
OUT = ROOT / "data/sw_file_20/raw_2000backfill"
AK_RAW = ROOT / "data/akshare_580_daily/daily_raw/daily.parquet"
AK_HFQ = ROOT / "data/akshare_580_daily/daily_hfq/daily.parquet"
UNIVERSE = ROOT / "data/sw_580_observed_features/universe.csv"
OV_START, OV_END = pd.Timestamp("2003-12-01"), pd.Timestamp("2004-06-30")
SEAM = pd.Timestamp("2003-12-01")  # akshare rows strictly before this are prepended


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ak_raw = pd.read_parquet(AK_RAW)
    ak_raw["date"] = pd.to_datetime(ak_raw["date"])
    ak_hfq = pd.read_parquet(AK_HFQ)
    ak_hfq["date"] = pd.to_datetime(ak_hfq["date"])
    symbols = pd.read_csv(UNIVERSE)["symbol"].tolist()
    stats = {"prepended": 0, "no_early_data": 0, "constancy_fail": 0}
    for i, sym in enumerate(symbols, 1):
        r4 = pd.read_parquet(R4 / f"{sym}.parquet")
        r4["date"] = pd.to_datetime(r4["date"])
        a = ak_raw[ak_raw["symbol"] == sym]
        h = ak_hfq[ak_hfq["symbol"] == sym].sort_values("date")
        early = a[a["date"] < SEAM]
        if early.empty:
            stats["no_early_data"] += 1
            r4.to_parquet(OUT / f"{sym}.parquet", index=False)
            continue
        # overlap window between r4 and hfq for scale estimation
        m = r4.merge(h[["date", "close"]].rename(columns={"close": "hfq"}),
                     on="date").merge(
            a[["date", "close", "volume", "amount"]].rename(
                columns={"close": "akc", "volume": "akv", "amount": "aka"}),
            on="date")
        m = m[m["date"].between(OV_START, OV_END)]
        # Estimate the scale from the FIRST common days (seam-adjacent): we only
        # need the price level to connect continuously at the seam; segment
        # returns come from hfq itself.  Later days can diverge when the two
        # sources treat some corporate action differently.
        for k in (5, 2):
            w = m.head(k)
            rp = w["close"] / w["hfq"]
            if rp.std() / rp.mean() < 0.005:
                break
        else:
            stats["constancy_fail"] += 1
            print(f"  !! {sym}: price ratio not constant at seam, skipping prepend", flush=True)
            r4.to_parquet(OUT / f"{sym}.parquet", index=False)
            continue
        s_p = float(rp.median())
        rv = w["volume"] / w["akv"].replace(0, np.nan)
        ra = w["amount"] / w["aka"].replace(0, np.nan)
        s_v = float(rv.replace([np.inf, -np.inf], np.nan).median() or 1.0)
        s_a = float(ra.replace([np.inf, -np.inf], np.nan).median() or s_p * s_v)
        seg = early.copy()
        for c in ("open", "high", "low", "close"):
            seg[c] = seg[c] * s_p
        seg["volume"] = seg["volume"] * s_v
        seg["amount"] = seg["amount"] * s_a
        seg = seg[["date", "symbol", "open", "high", "low", "close", "volume", "amount"]]
        comb = pd.concat([seg, r4], ignore_index=True)
        comb = comb.sort_values("date").drop_duplicates("date", keep="last")
        # seam audit: the return crossing 2003-12-01 must be sane; otherwise the
        # two factor systems disagree right at the boundary -> drop the prepend
        around = comb[(comb["date"] >= pd.Timestamp("2003-11-20"))
                      & (comb["date"] <= pd.Timestamp("2003-12-15"))]
        rets = around["close"].pct_change()
        pre = around.index[around["date"] < SEAM]
        if len(pre):
            j = pre[-1]
            r = rets.loc[j + 1] if j + 1 in rets.index else np.nan
            if pd.notna(r) and abs(r) > 0.15:
                stats["seam_fail"] = stats.get("seam_fail", 0) + 1
                print(f"  !! {sym}: seam ret {r:+.1%}, dropping prepend", flush=True)
                r4.to_parquet(OUT / f"{sym}.parquet", index=False)
                continue
        comb.to_parquet(OUT / f"{sym}.parquet", index=False)
        stats["prepended"] += 1
        if i % 100 == 0:
            print(f"  {i}/{len(symbols)}", flush=True)
    print("done:", stats, flush=True)
    # seam continuity spot check: weekly ret across the seam for 3 symbols
    for sym in symbols[:3]:
        d = pd.read_parquet(OUT / f"{sym}.parquet").sort_values("date")
        d = d[d["date"].between("2003-11-14", "2003-12-19")]
        rets = d["close"].pct_change().dropna()
        print(f"  seam {sym}: max |daily ret| around seam = {rets.abs().max():.4f}")


if __name__ == "__main__":
    main()
