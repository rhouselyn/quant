"""Download akshare (sina source) daily OHLCV for the SW-580 stock pool, 2000-01-01 to today.

Output: data/akshare_580_daily/daily_raw.parquet   (不复权)
        data/akshare_580_daily/daily_hfq.parquet   (后复权, for returns)

Codes: tmp_cache/sw580_codes.csv (one "000001.SZ" per line).
Usage: python scripts/download_akshare_580_daily.py [--test]
"""
import warnings

warnings.filterwarnings("ignore")
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODES_FILE = ROOT / "tmp_cache" / "sw580_codes.csv"
OUT_DIR = ROOT / "data" / "akshare_580_daily"
START = "2000-01-01"
END = time.strftime("%Y-%m-%d")
WORKERS = 4


def to_sina_symbol(code: str) -> str:
    num, exch = code.split(".")
    return ("sh" if exch == "SS" else "sz") + num


def fetch_one(code: str, adjust: str) -> pd.DataFrame:
    sym = to_sina_symbol(code)
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_daily(
                symbol=sym, start_date=START, end_date=END, adjust=adjust
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.reset_index() if "date" not in df.columns else df
            keep = [c for c in ["date", "open", "high", "low", "close",
                                "volume", "amount", "outstanding_share", "turnover"]
                    if c in df.columns]
            df = df[keep].copy()
            df.insert(1, "symbol", code)
            df["date"] = pd.to_datetime(df["date"])
            return df
        except Exception as e:
            if attempt == 2:
                print(f"[FAIL] {code} {adjust}: {type(e).__name__} {str(e)[:120]}", flush=True)
                return pd.DataFrame()
            time.sleep(2 * (attempt + 1) + random.random())


def download(adjust: str, out_name: str, codes: list[str]) -> None:
    parts, failed = [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_one, c, adjust): c for c in codes}
        done = 0
        for fut in as_completed(futs):
            c = futs[fut]
            df = fut.result()
            if df.empty:
                failed.append(c)
            else:
                parts.append(df)
            done += 1
            if done % 50 == 0:
                print(f"[{adjust}] {done}/{len(codes)} done, failed={len(failed)}", flush=True)
    if failed:
        print(f"[{adjust}] retrying {len(failed)} failed codes sequentially...", flush=True)
        still = []
        for c in failed:
            df = fetch_one(c, adjust)
            if df.empty:
                still.append(c)
            else:
                parts.append(df)
            time.sleep(0.5)
        failed = still
    out = pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"])
    out_dir = OUT_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "daily.parquet", index=False)
    print(f"[{adjust}] saved {len(out)} rows, {out['symbol'].nunique()} stocks, "
          f"failed={len(failed)} {failed[:10]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    codes = [l.strip() for l in CODES_FILE.read_text().splitlines() if l.strip()]
    if args.test:
        codes = ["000001.SZ", "600602.SS", "300543.SZ", "603979.SS"]
        print("TEST mode with", codes)
    print(f"{len(codes)} codes, range {START} to {END}", flush=True)

    download("hfq", "daily_hfq", codes)
    download("", "daily_raw", codes)


if __name__ == "__main__":
    main()
