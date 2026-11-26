"""Download fundamentals via eastmoney datacenter, one call per report quarter.

Merges 业绩报表 (yjbb: ROE/margins/growth/OCF) with 资产负债表 (zcfz: leverage).
Each row carries its announcement date -> true point-in-time alignment.

Output: data/akshare_580_daily/fin_indicators/yjbb_raw.parquet  (income/derived)
        data/akshare_580_daily/fin_indicators/zcfz_raw.parquet  (balance sheet)

Usage: python scripts/download_akshare_580_fin_em.py
"""
import warnings

warnings.filterwarnings("ignore")
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "akshare_580_daily" / "fin_indicators"
CODES_FILE = ROOT / "tmp_cache" / "sw580_codes.csv"
START_YEAR = 2005


def quarters(start_year: int) -> list[str]:
    out = []
    for y in range(start_year, pd.Timestamp.now().year + 1):
        for md in ("0331", "0630", "0930", "1231"):
            q = f"{y}{md}"
            if pd.Timestamp(q) <= pd.Timestamp.now() - pd.Timedelta(days=30):
                out.append(q)
    return out


def main() -> None:
    codes = set(l.strip().split(".")[0] for l in CODES_FILE.read_text().splitlines() if l.strip())
    qs = quarters(START_YEAR)
    print(f"{len(qs)} quarters from {qs[0]} to {qs[-1]}", flush=True)

    yj_parts, zc_parts, failed = [], [], []
    for i, q in enumerate(qs):
        for attempt in range(3):
            try:
                yj = ak.stock_yjbb_em(date=q)
                zc = ak.stock_zcfz_em(date=q)
                yj = yj[yj["股票代码"].astype(str).str.zfill(6).isin(codes)].copy()
                zc = zc[zc["股票代码"].astype(str).str.zfill(6).isin(codes)].copy()
                yj.insert(0, "report_date", pd.Timestamp(q))
                zc.insert(0, "report_date", pd.Timestamp(q))
                yj_parts.append(yj)
                zc_parts.append(zc)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"[FAIL] {q}: {type(e).__name__} {str(e)[:100]}", flush=True)
                    failed.append(q)
                else:
                    time.sleep(3 * (attempt + 1))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(qs)} quarters done, failed={len(failed)}", flush=True)
        time.sleep(0.3)

    keep_yj = {
        "report_date": "report_date", "股票代码": "symbol", "每股收益": "eps",
        "营业总收入-同比增长": "rev_yoy", "净利润-同比增长": "np_yoy",
        "每股净资产": "bps", "净资产收益率": "roe", "每股经营现金流量": "ocfps",
        "销售毛利率": "gpm", "最新公告日期": "ann_date",
    }
    keep_zc = {
        "report_date": "report_date", "股票代码": "symbol", "资产负债率": "debt_ratio",
        "股东权益合计": "equity", "公告日期": "ann_date",
    }
    yj = pd.concat(yj_parts, ignore_index=True)[list(keep_yj)].rename(columns=keep_yj)
    zc = pd.concat(zc_parts, ignore_index=True)[list(keep_zc)].rename(columns=keep_zc)

    yj["symbol"] = yj["symbol"].astype(str).str.zfill(6)
    zc["symbol"] = zc["symbol"].astype(str).str.zfill(6)
    for c in ["eps", "rev_yoy", "np_yoy", "bps", "roe", "ocfps", "gpm"]:
        yj[c] = pd.to_numeric(yj[c], errors="coerce")
    for c in ["debt_ratio", "equity"]:
        zc[c] = pd.to_numeric(zc[c], errors="coerce")
    yj["ann_date"] = pd.to_datetime(yj["ann_date"], errors="coerce")
    zc["ann_date"] = pd.to_datetime(zc["ann_date"], errors="coerce")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    yj.to_parquet(OUT_DIR / "yjbb_raw.parquet", index=False)
    zc.to_parquet(OUT_DIR / "zcfz_raw.parquet", index=False)
    print(f"saved yjbb {len(yj)} rows, zcfz {len(zc)} rows, failed quarters={failed}", flush=True)


if __name__ == "__main__":
    main()
