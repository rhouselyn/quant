"""Download fundamentals indicators (sina) + fund flow (eastmoney) for SW-580.

Output: data/akshare_580_daily/fin_indicators/fin.parquet    (quarterly, since 2000)
        data/akshare_580_daily/fund_flow/flow.parquet        (daily, last ~120 trading days)

Usage: python scripts/download_akshare_580_extra.py --part fin
       python scripts/download_akshare_580_extra.py --part flow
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

FIN_COLS = [
    "日期", "摊薄每股收益(元)", "每股净资产_调整前(元)", "每股经营性现金流(元)",
    "净资产收益率(%)", "加权净资产收益率(%)", "销售毛利率(%)", "销售净利率(%)",
    "主营业务利润率(%)", "营业利润率(%)", "主营业务收入增长率(%)", "净利润增长率(%)",
    "总资产增长率(%)", "净资产增长率(%)", "总资产周转率(次)", "资产负债率(%)",
    "流动比率", "速动比率", "经营现金净流量对销售收入比率(%)", "总资产(元)",
]


def to_em_market(code: str) -> str:
    return "sh" if code.endswith(".SS") else "sz"


def fetch_fin(code: str) -> pd.DataFrame:
    num = code.split(".")[0]
    for attempt in range(3):
        try:
            df = ak.stock_financial_analysis_indicator(symbol=num, start_year="2000")
            if df is None or df.empty:
                return pd.DataFrame()
            cols = [c for c in FIN_COLS if c in df.columns]
            df = df[cols].copy()
            df.insert(1, "symbol", code)
            for c in cols[2:]:
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
            df = df.rename(columns={"日期": "report_date"})
            df["report_date"] = pd.to_datetime(df["report_date"])
            return df
        except Exception as e:
            if attempt == 2:
                print(f"[FAIL-FIN] {code}: {type(e).__name__} {str(e)[:100]}", flush=True)
                return pd.DataFrame()
            time.sleep(2 * (attempt + 1) + random.random())


def fetch_flow(code: str) -> pd.DataFrame:
    num = code.split(".")[0]
    for attempt in range(3):
        try:
            df = ak.stock_individual_fund_flow(stock=num, market=to_em_market(code))
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.copy()
            df.insert(1, "symbol", code)
            df = df.rename(columns={"日期": "date"})
            df["date"] = pd.to_datetime(df["date"])
            for c in df.columns[2:]:
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
            return df
        except Exception as e:
            if attempt == 2:
                print(f"[FAIL-FLOW] {code}: {type(e).__name__} {str(e)[:100]}", flush=True)
                return pd.DataFrame()
            time.sleep(2 * (attempt + 1) + random.random())


def run(part: str, codes: list[str]) -> None:
    fetch = fetch_fin if part == "fin" else fetch_flow
    workers = 4 if part == "fin" else 3
    parts, failed = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, c): c for c in codes}
        done = 0
        for fut in as_completed(futs):
            df = fut.result()
            if df.empty:
                failed.append(futs[fut])
            else:
                parts.append(df)
            done += 1
            if done % 50 == 0:
                print(f"[{part}] {done}/{len(codes)} done, failed={len(failed)}", flush=True)
    if failed:
        print(f"[{part}] retrying {len(failed)} failed...", flush=True)
        still = []
        for c in failed:
            df = fetch(c)
            (still.append(c) if df.empty else parts.append(df))
            time.sleep(0.5)
        failed = still
    out = pd.concat(parts, ignore_index=True).sort_values(
        ["symbol", "report_date" if part == "fin" else "date"])
    d = OUT_DIR / ("fin_indicators" if part == "fin" else "fund_flow")
    d.mkdir(parents=True, exist_ok=True)
    out.to_parquet(d / ("fin.parquet" if part == "fin" else "flow.parquet"), index=False)
    print(f"[{part}] saved {len(out)} rows, {out['symbol'].nunique()} stocks, failed={len(failed)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["fin", "flow"], required=True)
    args = ap.parse_args()
    codes = [l.strip() for l in CODES_FILE.read_text().splitlines() if l.strip()]
    print(f"{len(codes)} codes, part={args.part}", flush=True)
    run(args.part, codes)


if __name__ == "__main__":
    main()
