"""Backfill exchange-listed option daily bars and publish an archive release."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from threading import local
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ashare_dataset import DEFAULT_ROOT, release_manifest, save_frame
from quant_mvp.dataset_store import atomic_json, file_sha256, utc_now, write_daily_chunk


FIRST = dict(SSE="2015-02-09", SZSE="2019-12-23", CFFEX="2019-12-23",
             SHFE="2018-09-21", DCE="2017-03-31", CZCE="2017-04-19",
             GFEX="2022-12-23", INE="2021-06-21")
SOURCES = {
    "CFFEX": "http://www.cffex.com.cn/sj/historysj/{key}/zip/{key}.zip",
    "CZCE": "https://www.czce.com.cn/cn/DFSStaticFiles/Option/{year}/{key}/OptionDataDaily.txt",
    "SHFE": "https://www.shfe.com.cn/data/tradedata/option/dailydata/kx{key}.dat",
    "INE": "https://www.ine.cn/data/tradedata/option/dailydata/kx{key}.dat",
    "GFEX": "http://www.gfex.com.cn/u/interfacesWebTiDayQuotes/loadList",
}
CFFEX_DAILY = "http://www.cffex.com.cn/fzjy/mrhq/{month}/{day}/{key}_1.csv"
GFEX_HEADERS = {
    "Origin": "http://www.gfex.com.cn",
    "Referer": "http://www.gfex.com.cn/gfex/rihq/hqsj_tjsj.shtml",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "application/json, text/javascript, */*; q=0.01",
}
CHINESE = {
    "合约代码": "contract_code", "品种代码": "contract_code",
    "今开盘": "open", "最高价": "high", "最低价": "low", "今收盘": "close",
    "今结算": "settlement", "前结算": "prev_settlement", "昨结算": "prev_settlement",
    "成交量": "volume_contracts", "成交量(手)": "volume_contracts",
    "持仓量": "open_interest", "空盘量": "open_interest",
    "成交额(万元)": "amount_10k_cny", "成交金额": "amount_10k_cny",
    "DELTA": "delta", "隐含波动率": "implied_volatility_pct",
    "隐含波动率(%)": "implied_volatility_pct", "行权量": "exercise_volume",
}
SHFE_COLUMNS = dict(
    INSTRUMENTID="contract_code", OPENPRICE="open", HIGHESTPRICE="high",
    LOWESTPRICE="low", CLOSEPRICE="close", SETTLEMENTPRICE="settlement",
    PRESETTLEMENTPRICE="prev_settlement", VOLUME="volume_contracts",
    OPENINTEREST="open_interest", TURNOVER="amount_10k_cny",
    DELTA="delta", EXECVOLUME="exercise_volume",
)
GFEX_COLUMNS = dict(
    delivMonth="contract_code", clearPrice="settlement", lastClear="prev_settlement",
    volumn="volume_contracts", openInterest="open_interest", turnover="amount_10k_cny",
    impliedVolatility="implied_volatility_pct", matchQtySum="exercise_volume",
)
NUMERIC = (
    "open", "high", "low", "close", "settlement", "prev_settlement",
    "volume_contracts", "open_interest", "amount_10k_cny", "delta",
    "implied_volatility_pct", "exercise_volume",
)
CONTRACT = re.compile(r"([A-Z]+\d{3,4})(MS)?-?([CP])-?(\d+(?:\.\d+)?)")
THREAD = local()


def request(url, **kwargs):
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
        THREAD.session.headers["User-Agent"] = "Mozilla/5.0"
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        for prefix in ("http://", "https://"):
            THREAD.session.mount(prefix, HTTPAdapter(max_retries=retry))
    method = "POST" if "data" in kwargs else "GET"
    response = THREAD.session.request(method, url, timeout=(8, 18), **kwargs)
    response.raise_for_status()
    return response.content


def decode_text(payload):
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("gb18030")


def normalize(frame, venue, day, content_hash):
    code = frame["contract_code"].astype("string").str.strip()
    parts = code.str.upper().str.extract(f"^{CONTRACT.pattern}$")
    selected = parts[0].notna()
    if not selected.any():
        raise ValueError("no option contracts in source")
    unmatched = code[~selected & code.str.match(r"^[A-Za-z]+\d.*[CPcp].*\d$", na=False)]
    if not unmatched.empty:
        raise ValueError(f"unrecognized option codes: {unmatched.unique()[:5].tolist()}")
    frame = frame.loc[selected]
    parts = parts.loc[selected]
    underlying = parts[0]
    if venue == "CZCE":
        # CZCE reuses YMM codes across decades. Resolve the expiry month from the report date.
        short = underlying.str.extract(r"^([A-Z]+)(\d)(\d{2})$")
        expiry_year = day.year // 10 * 10 + pd.to_numeric(short[1])
        expiry_year += 10 * ((expiry_year * 12 + pd.to_numeric(short[2])) < day.year * 12 + day.month)
        expanded = short[0] + (expiry_year % 100).astype("Int64").astype("string").str.zfill(2) + short[2]
        underlying = expanded.fillna(underlying)
    series = parts[1].fillna("")
    if venue == "CFFEX":
        index = underlying.str.extract(r"^([A-Z]+)", expand=False)
        asset = index.map({"IO": "000300.SH", "HO": "000016.SH", "MO": "000852.SH"}).fillna(underlying)
    else:
        asset = underlying
    result = pd.DataFrame({
        "trade_date": day, "venue": venue, "contract_code": code.loc[selected],
        "symbol": underlying + series + "-" + parts[2] + "-" + parts[3] + "." + venue,
        "underlying": asset, "call_put": parts[2], "strike": parts[3].astype("float64"),
        "content_hash": content_hash,
    })
    result["security_id"] = result["symbol"]
    for column in NUMERIC:
        values = frame.get(column, pd.Series(index=frame.index, dtype="float64"))
        values = values.astype("string").str.strip().str.replace(",", "", regex=False)
        result[column] = pd.to_numeric(
            values.replace(["", "-", "--", "—", "N/A"], pd.NA), errors="raise"
        ).astype("float64")
    result["amount_cny"] = result.pop("amount_10k_cny") * 10_000
    if result.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("duplicate option contract/date")
    return result


def decode_cffex(payload, day, content_hash):
    frame = pd.read_csv(StringIO(decode_text(payload)), dtype=str)
    frame.columns = frame.columns.str.strip().str.replace("Delta", "DELTA", regex=False)
    return normalize(frame.rename(columns=CHINESE), "CFFEX", day, content_hash)


def decode(payload, venue, days, content_hash):
    if venue == "CFFEX":
        if not payload.startswith(b"PK") and len(days) == 1:
            yield decode_cffex(payload, days[0], content_hash)
            return
        with ZipFile(BytesIO(payload)) as archive:
            names = set(archive.namelist())
            for day in days:
                member = f"{day:%Y%m%d}_1.csv"
                if member in names:
                    yield decode_cffex(archive.read(member), day, content_hash)
    elif venue == "CZCE":
        day, = days
        report = decode_text(payload)
        title, _, data = report.partition("\n")
        if day.isoformat() not in title and day.strftime("%Y%m%d") not in title:
            raise ValueError("CZCE report date mismatch")
        frame = pd.read_csv(StringIO(data), sep="|", dtype=str)
        frame.columns = frame.columns.str.strip().str.replace("（", "(", regex=False).str.replace("）", ")", regex=False)
        yield normalize(frame.rename(columns=CHINESE), venue, day, content_hash)
    elif venue == "GFEX":
        day, = days
        report = json.loads(payload)
        if report["code"] != "0" or report["param"]["trade_date"] != [day.strftime("%Y%m%d")]:
            raise ValueError("GFEX report date mismatch")
        frame = pd.DataFrame(report["data"]).rename(columns=GFEX_COLUMNS)
        yield normalize(frame, venue, day, content_hash)
    else:
        day, = days
        report = json.loads(payload)
        if re.sub(r"\D", "", str(report["report_date"])) != day.strftime("%Y%m%d"):
            raise ValueError("SHFE/INE report date mismatch")
        frame = pd.DataFrame(report["o_curinstrument"])
        ine = frame["PRODUCTGROUPID"].str.strip().isin({"sc", "lu", "nr", "bc"})
        frame = frame.loc[ine if venue == "INE" else ~ine]
        yield normalize(frame.rename(columns=SHFE_COLUMNS), venue, day, content_hash)


def fetch_job(root, venue, key, days):
    url = SOURCES[venue].format(key=key, year=key[:4])
    monthly = venue == "CFFEX" and len(key) == 6
    if venue == "CFFEX" and not monthly:
        url = CFFEX_DAILY.format(month=key[:6], day=key[-2:], key=key)
    cache_key = f"{key}_{days[-1]:%Y%m%d}" if monthly else key
    index = root / "raw" / "exchange" / "options" / venue / "requests" / f"{cache_key}.json"
    try:
        cached_request = index.exists()
        if cached_request:
            receipt = json.loads(index.read_text(encoding="utf-8"))
            payload = gzip.decompress((root / receipt["path"]).read_bytes())
            digest = receipt["sha256"]
            if sha256(payload).hexdigest() != digest:
                raise ValueError("cached raw payload hash mismatch")
        else:
            prior = index.with_name(f"{key}.json")
            if monthly and prior.exists():
                cached = json.loads(prior.read_text(encoding="utf-8"))
                payload = gzip.decompress((root / cached["path"]).read_bytes())
                with ZipFile(BytesIO(payload)) as archive:
                    missing = f"{days[-1]:%Y%m%d}_1.csv" not in archive.namelist()
                if missing or sha256(payload).hexdigest() != cached["sha256"]:
                    payload = request(url)
            elif venue == "GFEX":
                payload = request(url, data={"trade_date": key, "trade_type": "1"}, headers=GFEX_HEADERS)
            else:
                payload = request(url)
            digest = sha256(payload).hexdigest()
            raw = index.parent.parent / digest / "response.gz"
            receipt = dict(url=url, sha256=digest, path=raw.relative_to(root).as_posix(), recorded_at=utc_now())
        frames = list(decode(payload, venue, days, digest))
        if not frames:
            raise ValueError("no requested trading dates in source")
        if not cached_request:
            raw.parent.mkdir(parents=True, exist_ok=True)
            tmp = raw.with_name(f"{uuid4().hex}.partial")
            tmp.write_bytes(gzip.compress(payload, compresslevel=3))
            tmp.replace(raw)
            atomic_json(index, receipt)
        return pd.concat(frames, ignore_index=True), receipt, None
    except (requests.RequestException, ValueError, KeyError, OSError, EOFError, BadZipFile) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def fetch_venue(root, tmp, venue, expected, workers):
    observed, rows = set(), 0
    receipts, failures, contracts = [], {}, []
    keys = ["symbol", "security_id", "venue", "underlying", "call_put", "strike"]
    months = sorted({d.strftime("%Y%m") for d in expected})
    source_workers = min(workers, 2) if venue == "GFEX" else workers
    with ThreadPoolExecutor(max_workers=source_workers) as executor:
        # Monthly archives are small enough to prefetch in batches.
        step = workers if venue == "CFFEX" else 1
        for offset in range(0, len(months), step):
            jobs = []
            for month in months[offset:offset + step]:
                month_days = [d for d in expected if d.strftime("%Y%m") == month]
                jobs.extend([(month, month_days)] if venue == "CFFEX" else [
                    (f"{day:%Y%m%d}", [day]) for day in month_days
                ])
            results = executor.map(lambda job: fetch_job(root, venue, *job), jobs)
            frames = []
            for (key, job_days), (frame, receipt, failure) in zip(jobs, results):
                if failure:
                    failures[f"{venue}/{key}"] = failure
                else:
                    frames.append(frame)
                    receipts.append(receipt)
                if venue == "CFFEX":
                    found = set(frame["trade_date"]) if frame is not None else set()
                    for day in sorted(set(job_days) - found):
                        day_key = f"{day:%Y%m%d}"
                        daily, daily_receipt, daily_failure = fetch_job(root, venue, day_key, [day])
                        if daily_failure:
                            failures[f"{venue}/{day_key}"] = daily_failure
                        else:
                            frames.append(daily)
                            receipts.append(daily_receipt)
            if frames:
                bars = pd.concat(frames, ignore_index=True)
                rows += len(bars)
                observed.update(bars["trade_date"])
                write_daily_chunk(tmp / "option_daily", bars, int(months[offset]))
                contracts.append(bars.groupby(keys)["trade_date"].agg(
                    first_observed="min", last_observed="max"
                ).reset_index())
            print(f"{venue} {month} cumulative rows={rows:,} failures={len(failures)}", flush=True)
    return observed, rows, receipts, failures, contracts


def backfill(root, cutoff, venues, workers, start=None, revision=None):
    cutoff = date.fromisoformat(cutoff)
    start = date.fromisoformat(start) if start else min(map(date.fromisoformat, FIRST.values()))
    if start > cutoff:
        raise ValueError("start must be on or before cutoff")
    calendar = root / "calendar" / "sina_trade_dates.parquet"
    days = pd.read_parquet(calendar)["trade_date"].tolist()
    if cutoff > max(days):
        raise ValueError("extend the archive trading calendar before advancing the cutoff")
    venues = sorted(set(venues))
    release = f"options_exchange_{start:%Y%m%d}_{cutoff:%Y%m%d}_{'_'.join(venues).lower()}"
    if revision:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", revision):
            raise ValueError("invalid release revision")
        release += f"_{revision}"
    manifest_path = root / "manifests" / f"{release}.json"
    if manifest_path.exists():
        print(f"already published {release}", flush=True)
        return
    tmp = root / "staging" / f"{release}_{uuid4().hex}"
    coverage, receipts, failures, contracts = {}, [], {}, []
    expected_days = {
        venue: [d for d in days if max(start, date.fromisoformat(first)) <= d <= cutoff]
        for venue, first in FIRST.items()
    }
    with ThreadPoolExecutor(max_workers=len(venues)) as executor:
        downloads = {venue: executor.submit(fetch_venue, root, tmp, venue, expected_days[venue], workers)
                     for venue in venues}
        for venue in FIRST:
            expected = expected_days[venue]
            observed, rows = set(), 0
            if venue in downloads:
                observed, rows, source_receipts, source_failures, source_contracts = downloads[venue].result()
                receipts.extend(source_receipts)
                failures.update(source_failures)
                contracts.extend(source_contracts)
            coverage[venue] = dict(
                rows=rows, expected_sessions=len(expected), observed_sessions=len(observed),
                first=str(min(observed)) if observed else None, last=str(max(observed)) if observed else None,
                missing_sessions=[d.isoformat() for d in expected if d not in observed] if venue in venues else None,
            )
    if not contracts:
        raise RuntimeError(f"no option data downloaded: {failures}")
    keys = ["symbol", "security_id", "venue", "underlying", "call_put", "strike"]
    roster = pd.concat(contracts, ignore_index=True).groupby(keys, as_index=False).agg(
        first_observed=("first_observed", "min"), last_observed=("last_observed", "max")
    )
    save_frame(roster, tmp / "option_contracts" / "contracts.parquet")
    complete = all(c["observed_sessions"] == c["expected_sessions"] for c in coverage.values())
    release_manifest(
        root, release, tmp, ["option_daily", "option_contracts"],
        status="complete" if complete else "partial", start=start.isoformat(), cutoff=cutoff.isoformat(),
        venues=venues, coverage=coverage, requests=receipts, failures=failures,
        calendar_sha256=file_sha256(calendar), contract_count=len(roster),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cutoff", required=True, help="inclusive last settled trading date")
    parser.add_argument("--start", help="inclusive first trading date")
    parser.add_argument("--revision", help="suffix for a new release when retrying a published cutoff")
    parser.add_argument("--venues", nargs="+", choices=sorted(SOURCES), default=list(SOURCES))
    parser.add_argument("--workers", type=int, default=4)
    backfill(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
