"""Akshare data refresh chain: weekly incremental update of the 580 universe.

Replaces the yahoo refresh (extend_raw_2004.py) for the akshare-hfq pipeline.
Steps (each idempotent, run whatever is stale):

  1. daily bars   : incrementally append new sina bars to
                    data/akshare_580_daily/daily_{hfq,raw}/daily.parquet.
                    hfq factors are anchored at listing and append-only, so
                    appending is adjustment-safe; every fetch keeps a 10-day
                    overlap with the stored tail and the overlapping closes
                    must match exactly, otherwise that symbol is refetched in
                    full (guards against any upstream factor revision).
  2. fundamentals : append any report quarters of stock_yjbb_em / stock_zcfz_em
                    (2005Q1..latest, quarter-by-quarter) that are missing.
  3. raw export   : rewrite data/sw_file_20/raw_ak2000/*.parquet with
                    cutoff = anchor Friday (build_raw_ak2000 logic).
  4. weekly cache : with --build-cache, re-run prepare_hierarchy_580_mon.py
                    (n_weeks = Fridays 2000-01-07..anchor) into
                    data/sw_580_observed_features_2000_fri_path30 and re-apply
                    scripts/add_fin_features.py (train-window median fill,
                    train_end 2018-01-05, the deployed fin model's rule).

Usage:
  python scripts/update_akshare_data.py                 # steps 1-3
  python scripts/update_akshare_data.py --build-cache   # steps 1-4
  python scripts/update_akshare_data.py --now 2026-11-07
"""
import argparse
import random
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

import threading

ROOT = Path(__file__).resolve().parents[1]
AK = ROOT / "data/akshare_580_daily"
RAW_OUT = ROOT / "data/sw_file_20/raw_ak2000"
CACHE = ROOT / "data/sw_580_observed_features_2000_fri_path30"
CAL_START = "2000-01-07"
FIN_TRAIN_END = "2018-01-05"  # fill-median window of the deployed fin model
WORKERS = 4
OVERLAP_DAYS = 10
# py_mini_racer (akshare's js engine) aborts the whole process at C level when
# several threads initialize it concurrently -> serialize all akshare calls.
AK_LOCK = threading.Lock()


def last_friday(today) -> pd.Timestamp:
    return pd.Timestamp(today).normalize() - pd.Timedelta(
        days=(pd.Timestamp(today).dayofweek - 4) % 7)


def to_sina_symbol(code: str) -> str:
    num, exch = code.split(".")
    return ("sh" if exch == "SS" else "sz") + num


def fetch_window(code: str, start: str, end: str, adjust: str):
    import akshare as ak
    sym = to_sina_symbol(code)
    for attempt in range(3):
        try:
            with AK_LOCK:
                df = ak.stock_zh_a_daily(symbol=sym, start_date=start,
                                         end_date=end, adjust=adjust)
            if df is None or df.empty:
                return None
            if "date" not in df.columns:
                df = df.reset_index()
            keep = [c for c in ["date", "open", "high", "low", "close",
                                "volume", "amount", "outstanding_share",
                                "turnover"] if c in df.columns]
            df = df[keep].copy()
            df.insert(1, "symbol", code)
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date")
        except Exception as e:
            if attempt == 2:
                print(f"[FAIL] {code} {adjust}: {type(e).__name__} {e}", flush=True)
                return None
            time.sleep(2 * (attempt + 1) + random.random())


def step_daily(anchor: pd.Timestamp) -> None:
    stored = {}
    for name in ("daily_hfq", "daily_raw"):
        p = AK / name / "daily.parquet"
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"])
        stored[name] = df

    anchor_ts = anchor
    stale = {}
    for code, g in stored["daily_raw"].groupby("symbol"):
        last = g["date"].max()
        if last < anchor_ts - pd.Timedelta(days=3):
            stale[code] = last
    print(f"[daily] {len(stale)} of {stored['daily_raw']['symbol'].nunique()} "
          f"symbols need refresh (anchor {anchor_ts.date()})", flush=True)
    if not stale:
        return

    start = (min(stale.values()) - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y%m%d")
    end = anchor_ts.strftime("%Y%m%d")
    new_bars = {"daily_hfq": [], "daily_raw": []}
    failed = []

    def work(code):
        hfq = fetch_window(code, start, end, "hfq")
        raw = fetch_window(code, start, end, "")
        return code, hfq, raw

    # pre-warm akshare's js engine (py_mini_racer) single-threaded: its V8
    # platform aborts the process if several threads initialize it
    # concurrently.  The warm-up call is real work for the first symbol.
    codes = list(stale)
    first_code, first_hfq, first_raw = work(codes[0])
    if first_hfq is None or first_raw is None:
        failed.append(first_code)
    else:
        new_bars["daily_hfq"].append(first_hfq)
        new_bars["daily_raw"].append(first_raw)
    remaining = codes[1:]

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(work, c) for c in remaining]
        for i, fut in enumerate(as_completed(futs), 1):
            code, hfq, raw = fut.result()
            if hfq is None or raw is None:
                failed.append(code)
                continue
            ok = True
            for name, new in (("daily_hfq", hfq), ("daily_raw", raw)):
                old = stored[name]
                o = old[old.symbol == code].sort_values("date")
                # overlap check: closes on shared dates must match exactly,
                # otherwise the adjustment series was revised -> full refetch
                m = o.merge(new[["date", "close"]], on="date", suffixes=("_o", "_n"))
                if len(m) and (m.close_o - m.close_n).abs().max() > 1e-6:
                    full = fetch_window(code, "20000101", end,
                                        "hfq" if name == "daily_hfq" else "")
                    if full is None:
                        ok = False
                        break
                    new = full
                new_bars[name].append(new)
            if not ok:
                failed.append(code)
            if i % 50 == 0:
                print(f"[daily] {i}/{len(stale)} refreshed, failed={len(failed)}",
                      flush=True)

    for name in ("daily_hfq", "daily_raw"):
        if not new_bars[name]:
            continue
        add = pd.concat(new_bars[name], ignore_index=True)
        df = pd.concat([stored[name], add], ignore_index=True)
        df = df.sort_values(["symbol", "date"]).drop_duplicates(
            ["symbol", "date"], keep="last")
        out = AK / name / "daily.parquet"
        df.to_parquet(out, index=False)
        print(f"[daily] {name}: +{len(add)} rows -> {len(df)} total "
              f"({df['symbol'].nunique()} stocks, through {df['date'].max().date()})",
              flush=True)
    if failed:
        print(f"[daily] FAILED (kept old bars): {failed}", flush=True)


KEEP_YJ = {"report_date": "report_date", "股票代码": "symbol", "每股收益": "eps",
           "营业总收入-同比增长": "rev_yoy", "净利润-同比增长": "np_yoy",
           "每股净资产": "bps", "净资产收益率": "roe", "每股经营现金流量": "ocfps",
           "销售毛利率": "gpm", "最新公告日期": "ann_date"}
KEEP_ZC = {"report_date": "report_date", "股票代码": "symbol", "资产负债率": "debt_ratio",
           "股东权益合计": "equity", "公告日期": "ann_date"}
FIN_COLS = ["symbol", "report_date", "eps", "rev_yoy", "np_yoy", "bps",
            "roe", "ocfps", "gpm", "ann_date"]


def fetch_quarter(q: str, codes: set[str]):
    """Mirror download_akshare_580_fin_em.py per-quarter processing exactly."""
    import akshare as ak
    for attempt in range(3):
        try:
            yj = ak.stock_yjbb_em(date=q)
            zc = ak.stock_zcfz_em(date=q)
            yj = yj[yj["股票代码"].astype(str).str.zfill(6).isin(codes)].copy()
            zc = zc[zc["股票代码"].astype(str).str.zfill(6).isin(codes)].copy()
            yj.insert(0, "report_date", pd.Timestamp(q))
            zc.insert(0, "report_date", pd.Timestamp(q))
            yj = yj[list(KEEP_YJ)].rename(columns=KEEP_YJ)
            zc = zc[list(KEEP_ZC)].rename(columns=KEEP_ZC)
            yj["symbol"] = yj["symbol"].astype(str).str.zfill(6)
            zc["symbol"] = zc["symbol"].astype(str).str.zfill(6)
            for c in ["eps", "rev_yoy", "np_yoy", "bps", "roe", "ocfps", "gpm"]:
                yj[c] = pd.to_numeric(yj[c], errors="coerce")
            for c in ["debt_ratio", "equity"]:
                zc[c] = pd.to_numeric(zc[c], errors="coerce")
            yj["ann_date"] = pd.to_datetime(yj["ann_date"], errors="coerce")
            zc["ann_date"] = pd.to_datetime(zc["ann_date"], errors="coerce")
            return yj, zc
        except Exception as e:
            if attempt == 2:
                print(f"[fin] quarter {q} failed: {type(e).__name__} {e}", flush=True)
                return None, None
            time.sleep(3 * (attempt + 1))


def step_fundamentals() -> None:
    yj_path = AK / "fin_indicators/yjbb_raw.parquet"
    zc_path = AK / "fin_indicators/zcfz_raw.parquet"
    yj = pd.read_parquet(yj_path)
    zc = pd.read_parquet(zc_path)
    codes = set(l.strip().split(".")[0]
                for l in (ROOT / "tmp_cache/sw580_codes.csv").read_text().splitlines()
                if l.strip())
    today = pd.Timestamp.today()
    want = []
    for yy in range(2005, today.year + 1):
        for q in ("0331", "0630", "0930", "1231"):
            d = pd.Timestamp(f"{yy}{q}")
            if d <= today - pd.Timedelta(days=30):
                want.append(f"{yy}{q}")
    yj_have = set(yj["report_date"].dt.strftime("%Y%m%d"))
    zc_have = set(zc["report_date"].dt.strftime("%Y%m%d"))
    todo = [d for d in want if d not in yj_have or d not in zc_have]
    print(f"[fin] {len(todo)} quarters to fetch: {todo[:4]}{'...' if len(todo) > 4 else ''}",
          flush=True)
    if not todo:
        return
    yj_parts, zc_parts = [], []
    for d in todo:
        yj_new, zc_new = fetch_quarter(d, codes)
        if yj_new is None:
            continue
        yj_parts.append(yj_new)
        zc_parts.append(zc_new)
        time.sleep(0.3)
    if yj_parts:
        yj2 = pd.concat([yj[FIN_COLS]] + [p[FIN_COLS] for p in yj_parts],
                        ignore_index=True)
        yj2 = yj2.sort_values(["symbol", "report_date"]).drop_duplicates(
            ["symbol", "report_date"], keep="last")
        yj2.to_parquet(yj_path, index=False)
        print(f"[fin] yjbb +{sum(len(p) for p in yj_parts)} -> {len(yj2)} rows", flush=True)
        zc2 = pd.concat([zc[["symbol", "report_date", "debt_ratio", "equity", "ann_date"]]]
                        + [p[["symbol", "report_date", "debt_ratio", "equity", "ann_date"]]
                           for p in zc_parts], ignore_index=True)
        zc2 = zc2.sort_values(["symbol", "report_date"]).drop_duplicates(
            ["symbol", "report_date"], keep="last")
        zc2.to_parquet(zc_path, index=False)
        print(f"[fin] zcfz +{sum(len(p) for p in zc_parts)} -> {len(zc2)} rows", flush=True)


def step_raw_export(anchor: pd.Timestamp) -> None:
    cmd = [sys.executable, "scripts/build_raw_ak2000.py", "--cutoff", str(anchor.date())]
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("raw export failed")
    print(f"[raw] exported raw_ak2000 (cutoff {anchor.date()})", flush=True)


def step_cache(anchor: pd.Timestamp) -> None:
    n_weeks = len(pd.date_range(CAL_START, anchor, freq="W-FRI"))
    cmd = [sys.executable, "scripts/prepare_hierarchy_580_mon.py",
           "--freq", "W-FRI", "--start", CAL_START, "--n-weeks", str(n_weeks),
           "--valid-start", "939", "--path-set", "path6",
           "--out", str(CACHE), "--raw-dir", "data/sw_file_20/raw_ak2000",
           "--cutoff", str(anchor.date())]
    print("[cache] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("cache build failed")
    r = subprocess.run([sys.executable, "scripts/add_fin_features.py",
                        str(CACHE), FIN_TRAIN_END], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("fin feature merge failed")
    print(f"[cache] rebuilt {CACHE} (n_weeks={n_weeks}) with fin features", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", default=None, help="override today (YYYY-MM-DD)")
    ap.add_argument("--build-cache", action="store_true",
                    help="also rebuild the weekly cache + fin features")
    ap.add_argument("--skip-daily", action="store_true")
    ap.add_argument("--skip-fin", action="store_true")
    args = ap.parse_args()

    anchor = last_friday(args.now or pd.Timestamp.today())
    print(f"anchor Friday = {anchor.date()}", flush=True)
    if not args.skip_daily:
        step_daily(anchor)
    if not args.skip_fin:
        step_fundamentals()
    step_raw_export(anchor)
    if args.build_cache:
        step_cache(anchor)
    print("update complete", flush=True)


if __name__ == "__main__":
    main()
