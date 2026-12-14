"""Prepare published index bars and cross-sectional observations from the archived A-share tape."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from run_cross_rank_expert import FEATURES, save, sha

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "outputs/market_bar_inputs_v1/sources"
RELEASE = "sina_6ca61729c2fcbc21"
SILVER = ROOT / "data/ashare_v2/silver" / RELEASE
MANIFEST = ROOT / "data/ashare_v2/manifests" / (RELEASE + ".json")
END = pd.Timestamp("2026-10-09")
MARKET = "399317"
SECTORS = tuple(str(c) for c in range(399381, 399391))
URL = "https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat"
sys.path.insert(0, str(ROOT / "src"))
from quant_mvp.data import add_features
from prepare_hierarchy_580_mon import path_features


def fetch():
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    def one(code):
        start = "2005-02-03" if code == MARKET else "2011-12-02"
        params = dict(indexCode=code, startDate=start, endDate=str(END.date()), frequency="day")
        path = RAW / (code + ".json")
        if not path.exists():
            response = requests.get(URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()["data"]
            assert data["indexCode"] == code and len(data["data"]) > 1000
            save(path, lambda p: p.write_bytes(response.content))
        df = read_index(code)
        assert df.index.min() >= pd.Timestamp(start) and df.index.max() == END
        return dict(code=code, params=params, sha256=sha(path), rows=len(df), first=str(df.index.min().date()),
                    last=str(df.index.max().date()))
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(one, (MARKET, *SECTORS)))
    save(RAW/"sources.json", lambda p: p.write_text(json.dumps(dict(url=URL, files=files), indent=2), encoding="utf8"))


def read_index(code):
    data = json.loads((RAW/(code + ".json")).read_bytes())["data"]
    assert str(data["indexCode"]) == code
    t = pd.DataFrame(data["data"], columns=data["item"])
    t["date"] = pd.to_datetime(t.timestamp, errors="raise")
    t = t.set_index("date", verify_integrity=True).sort_index()
    t = t[["open","high","low","close","volume","amount"]].apply(pd.to_numeric)
    return t.where(t.gt(0))


def weekly_candle(daily):
    # Only true observations define bars. A close-only vendor day cannot supply a weekly high or low.
    bars = daily.resample("W-FRI").agg(dict(open="first", high="max", low="min", close="last", volume="sum", amount="sum"))
    counts = daily.resample("W-FRI").count()
    for name in bars:
        bars.loc[(counts[name] < counts.close) | counts.close.eq(0), name] = np.nan
    bars = bars.dropna(subset=["close"]).rename_axis("date").reset_index().assign(symbol="index")
    feature = add_features(bars).set_index("date")[FEATURES[:24]]
    path = path_features(daily.reset_index(), "W-FRI")
    path.loc[(counts.open < counts.close).reindex(path.index, fill_value=True), ["d_on","d_in","d_onn"]] = np.nan
    path.loc[(counts.amount < counts.close).reindex(path.index, fill_value=True), "d_back"] = np.nan
    return feature.join(path).reindex(columns=FEATURES)


def sector_state(prices, market):
    weekly = prices.resample("W-FRI").last().dropna(how="all")
    ret = np.log(weekly).diff()
    five = np.log(weekly).diff(5)
    broad = np.log(market.resample("W-FRI").last().reindex(weekly.index)).diff()
    t = pd.DataFrame(dict(beat_market=ret.gt(broad,axis=0).mean(axis=1), dispersion1=ret.std(axis=1,ddof=0),
                          dispersion5=five.std(axis=1,ddof=0), rising5=five.gt(0).mean(axis=1)))
    return t.where((ret.notna().all(axis=1) & five.notna().all(axis=1) & broad.notna()), axis=0)


def breadth_year(out, year, hashes):
    parts = sorted(p for p in hashes if p.startswith("daily/") and f"/year={year}/" in p)
    assert parts
    path = out / f"breadth_{year}.parquet"
    fields = ["trade_date","security_id","traded","open_raw","high_raw","low_raw","close_raw"]
    if path.exists():
        return pd.read_parquet(path)
    blocks = []
    for name in parts:
        file = SILVER/name
        assert sha(file) == hashes[name], name
        t = pq.ParquetFile(file).read(columns=fields).to_pandas()
        blocks.append(t.loc[t.traded,fields[:2]+fields[3:]])
    t = pd.concat(blocks,ignore_index=True)
    t.trade_date = pd.to_datetime(t.trade_date)
    t = t[t.trade_date.le(END)]
    assert not t.duplicated(["trade_date","security_id"]).any(), year
    h,l = t.high_raw,t.low_raw
    t = t[(l>0)&(t.close_raw.between(l,h))&(t.open_raw.between(l,h))].copy()
    t["intraday"] = t.close_raw / t.open_raw - 1
    t["up"] = t.intraday.gt(0)
    t["fall3"] = t.intraday.le(-.03)
    t["near_high"] = ((t.close_raw-t.low_raw) / (t.high_raw-t.low_raw).replace(0,np.nan)).ge(.8).astype(float).where(t.high_raw.gt(t.low_raw))
    g=t.groupby("trade_date")
    d=g[["up","fall3","near_high"]].mean().astype(float)
    d["iqr"] = g.intraday.quantile(.75) - g.intraday.quantile(.25)
    d["stocks"] = g.size()
    save(path,lambda p:d.to_parquet(p))
    return d


def build(out):
    release=json.loads(MANIFEST.read_text())
    raw=read_index(MARKET)
    market=weekly_candle(raw).add_prefix("bar_")
    check_date=pd.Timestamp("2017-12-15")
    pd.testing.assert_frame_equal(market.loc[:check_date],weekly_candle(raw.loc[:check_date]).add_prefix("bar_"))
    prices={}; sector_bars=[]
    for code in SECTORS:
        tape=read_index(code)
        prices[code]=tape.close
        sector_bars.append(weekly_candle(tape).assign(code=code).rename_axis("date").reset_index())
    save(out/"industry_bars.parquet",lambda p:pd.concat(sector_bars).to_parquet(p,index=False))
    sector=sector_state(pd.DataFrame(prices), raw.close).add_prefix("sector_")
    parts=[breadth_year(out,year,release["files"]) for year in range(2009,2027)]
    stocks=pd.concat(parts).sort_index()
    assert stocks.index.is_unique and stocks.stocks.min()>100
    wide=stocks.drop(columns="stocks").resample("W-FRI").mean().add_prefix("wide_")
    # Holidays retain the last public close. Missing market observations on an open week remain missing.
    w=market.join(sector).join(wide)
    assert not w.isna().all(axis=1).any()
    save(out/"context.parquet",lambda p:w.to_parquet(p))
    save(out/"coverage.csv",lambda p:stocks.stocks.groupby(stocks.index.year).agg(["min","median","max","last"]).to_csv(p))
