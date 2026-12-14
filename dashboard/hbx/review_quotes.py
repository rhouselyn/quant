"""Reuse raw AkShare bars already downloaded by the QQ evening review."""

import os
from pathlib import Path

from market import SOURCE, download, validate


def review_path(now):
    directory = Path(os.getenv("HBX_REVIEW_RAW_DIR", "/opt/hbx/review"))
    return directory / f"review-{now.date().isoformat()}.parquet"


def review_rows(now):
    import pandas as pd

    source = review_path(now)
    if not source.is_file():
        return {}
    frame = pd.read_parquet(source, columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    result = {}
    for symbol, group in frame.groupby("symbol"):
        group = group.sort_values("date").drop_duplicates("date", keep="last")
        if group["date"].iloc[-1].date() == now.date() and len(group) >= 450:
            result[symbol.split(".")[0]] = group.tail(450)
    return result


def adjusted_from_review(symbol, now, raw):
    import akshare
    import pandas as pd

    fetch = getattr(akshare, "stock_zh_a_daily_sina", None) or akshare.stock_zh_a_daily
    factors = fetch(symbol=symbol, adjust="qfq-factor")
    factors["date"] = pd.to_datetime(factors["date"]).astype("datetime64[ns]")
    factors["qfq_factor"] = pd.to_numeric(factors["qfq_factor"])
    merged = pd.merge_asof(raw, factors.sort_values("date"), on="date")
    prices = ["open", "close", "high", "low"]
    merged[prices] = merged[prices].div(merged["qfq_factor"], axis=0).round(2)
    rows = [(day.isoformat()[:10], o, c, h, l, v)
            for day, o, c, h, l, v in merged[["date", *prices, "volume"]].itertuples(index=False, name=None)]
    return SOURCE, validate(rows, now)


def fetch_for_review(symbol, now, raw):
    if raw is not None:
        try:
            return adjusted_from_review(symbol, now, raw)
        except (OSError, KeyError, TypeError, IndexError, ValueError):
            pass
    return download(symbol, now)
