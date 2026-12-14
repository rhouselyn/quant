"""沪深京名单与 AkShare 前复权日线缓存。"""

import csv
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from functools import lru_cache
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("HBX_DATA", ROOT / "data"))
CACHE = Path(os.environ.get("HBX_MARKET_DB", ROOT / "outputs/hbx/market.sqlite3"))
CHINA = timezone(timedelta(hours=8))
SOURCE = "AkShare · 新浪前复权"
AKSHARE_DAILY_LOCK = Lock()


@lru_cache(maxsize=1)
def industries():
    audit = DATA / "sw_file_20" / "classification_audit.csv"
    source = audit if audit.is_file() else DATA / "universe_full_1893.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return {row["code"]: row["industry_l1"] for row in csv.DictReader(stream) if row["industry_l1"]}


def build_catalog(rows):
    result = {}
    for code, name in rows:
        code = str(code).zfill(6)
        if not re.fullmatch(r"(?:60|68|00|30|92|8[237]|43)\d{4}", code):
            continue
        exchange = "sh" if code.startswith(("60", "68")) else "sz" if code.startswith(("00", "30")) else "bj"
        result[code] = dict(code=code, name=str(name).strip() or code,
                            industry=industries().get(code, "未分类"), symbol=exchange + code)
    return result


@lru_cache(maxsize=1)
def local_catalog():
    with (DATA / "current_a_stock_names_20260916.csv").open(encoding="utf-8-sig", newline="") as stream:
        return build_catalog((row["code"], row["name"]) for row in csv.DictReader(stream))


def connect():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE)
    conn.execute("""CREATE TABLE IF NOT EXISTS sync_runs (
        day TEXT PRIMARY KEY, universe TEXT NOT NULL, manifest TEXT NOT NULL,
        state TEXT NOT NULL, heartbeat TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS quotes (
        code TEXT PRIMARY KEY, day TEXT NOT NULL, basis TEXT NOT NULL, bars TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS failed_quotes (
        day TEXT NOT NULL, code TEXT NOT NULL, error TEXT NOT NULL, PRIMARY KEY (day, code))""")
    return conn


def catalog():
    if CACHE.is_file():
        with closing(connect()) as conn:
            row = conn.execute("SELECT universe FROM sync_runs ORDER BY day DESC LIMIT 1").fetchone()
        if row:
            stocks = json.loads(row[0])
            mapping = industries()
            return {code: {**stock, "industry": mapping.get(code, stock["industry"])}
                    for code, stock in stocks.items()}
    return local_catalog()


def validate(quotes, now):
    if not quotes:
        raise ValueError("行情未返回日线。")
    today = now.date().isoformat()
    bars = []
    for day, o, c, h, l, volume, *_ in quotes:
        if day > today or (day == today and now.time() < time(15, 5)):
            continue
        o, c, h, l, volume = map(float, (o, c, h, l, volume))
        if not (all(isfinite(v) for v in (o, c, h, l, volume))
                and 0 < l <= min(o, c) <= max(o, c) <= h and volume >= 0
                and (not bars or day > bars[-1][0])):
            raise ValueError("日线日期或价格异常。")
        bars.append((day, o, h, l, c, volume))
    if not bars:
        raise ValueError("行情未返回已收盘日线。")
    return bars


def download(symbol, now):
    import akshare

    fetch = getattr(akshare, "stock_zh_a_daily_sina", None) or akshare.stock_zh_a_daily
    first = (now.date() - timedelta(days=900)).strftime("%Y%m%d")
    last = now.date().strftime("%Y%m%d")
    try:
        # Installed AkShare uses MiniRacer, whose initialization must be serialized per process.
        with AKSHARE_DAILY_LOCK:
            prices = fetch(symbol=symbol, start_date=first, end_date=last, adjust="qfq")
        fields = ["date", "open", "close", "high", "low", "volume"]
        quotes = [(day.isoformat()[:10], o, c, h, l, v)
                  for day, o, c, h, l, v in prices[fields].itertuples(index=False, name=None)]
        return SOURCE, validate(quotes, now)[-450:]
    except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError("AkShare 暂时无法提供有效前复权日线。") from exc


@lru_cache(maxsize=128)
def live(symbol, cache_bucket):
    return download(symbol, datetime.now(CHINA))


def latest(stock, now):
    day = now.date() if now.time() >= time(15, 5) else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    if CACHE.is_file():
        with closing(connect()) as conn:
            row = conn.execute("SELECT basis,bars FROM quotes WHERE code=? AND day=?",
                               (stock["code"], day.isoformat())).fetchone()
        if row and row[0] == SOURCE:
            return row[0], json.loads(row[1])
    basis, bars = live(stock["symbol"], int(now.timestamp()) // 300)
    if bars[-1][0] <= day.isoformat():
        with closing(connect()) as conn, conn:
            conn.execute("""INSERT INTO quotes VALUES (?,?,?,?) ON CONFLICT(code) DO UPDATE
                SET day=excluded.day,basis=excluded.basis,bars=excluded.bars
                WHERE excluded.day>quotes.day OR
                    (excluded.day=quotes.day AND quotes.basis<>excluded.basis)""",
                         (stock["code"], day.isoformat(), basis, json.dumps(bars, separators=(",", ":"))))
    return basis, bars
