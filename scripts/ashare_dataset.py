"""Discover, download, audit and query immutable A-share daily archives."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import inspect
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from threading import Lock, local
import time
from unittest.mock import patch
from uuid import uuid4

import akshare as ak
import pandas as pd
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_mvp.dataset_store import (
    atomic_json, board_for, canonical_symbol, file_sha256, load_dataset,
    normalize_bars, utc_now, valid_ohlcv, write_daily_chunk,
)


DEFAULT_ROOT = Path("data/ashare_v2")
CAL_URL = "https://finance.sina.com.cn/realstock/company/klc_td_sh.txt"
SINA_URL = "https://finance.sina.com.cn/realstock/company/{}/hisdata_klc2/klc_kl.js"
BJ_MAP_URL = "https://www.bse.cn/service/code_mapping.html"
BJ_OPEN = date(2021, 11, 15)
MASTER_TASKS = [
    ("sh_main", ak.stock_info_sh_name_code, {"symbol": "主板A股"}, "SH", "listed"),
    ("sh_star", ak.stock_info_sh_name_code, {"symbol": "科创板"}, "SH", "listed"),
    ("sz_listed", ak.stock_info_sz_name_code, {"symbol": "A股列表"}, "SZ", "listed"),
    ("bj_listed", ak.stock_info_bj_name_code, {}, "BJ", "listed"),
    ("sh_delisted", ak.stock_info_sh_delist, {"symbol": "全部"}, "SH", "delisted"),
    ("sz_delisted", ak.stock_info_sz_delist, {"symbol": "终止上市公司"}, "SZ", "delisted"),
    ("sz_suspended", ak.stock_info_sz_delist, {"symbol": "暂停上市公司"}, "SZ", "suspended"),
]
SDK = inspect.getmodule(ak.stock_zh_a_daily)
THREAD = local()


def save_bytes(root, provider, dataset, payload, suffix):
    sha = hashlib.sha256(payload).hexdigest()
    path = root / "raw" / provider / dataset / sha / f"response.{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(f"{path.name}.{uuid4().hex}.partial")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return sha, path


def save_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.partial")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def decode_sina(body):
    # Call only the SDK's bundled decoder with data, never execute the response as JavaScript.
    match = re.search(rb'=\s*"([A-Za-z0-9+/]+)"\s*;', body)
    if not match:
        raise ValueError("Sina response has no compressed series")
    if not hasattr(THREAD, "decoder"):
        THREAD.decoder = SDK.py_mini_racer.MiniRacer()
        THREAD.decoder.eval(SDK.hk_js_decode)
    return THREAD.decoder.call("d", match[1].decode("ascii"))


def calendar(root):
    response = requests.get(CAL_URL, timeout=(8, 20))
    response.raise_for_status()
    sha, _ = save_bytes(root, "sina", "calendar", response.content, "txt")
    dates = set(pd.to_datetime(decode_sina(response.content)).date)
    correction = date(1992, 5, 4)
    missing = correction not in dates
    dates = sorted(dates | {correction})
    if dates[0] != date(1990, 12, 19) or len(dates) < 8_700:
        raise ValueError("unexpected calendar range")
    out = root / "calendar" / "sina_trade_dates.parquet"
    save_frame(pd.DataFrame({
        "trade_date": dates,
        "calendar_source": ["sina_sdk_manual_correction" if d == correction and missing else "sina" for d in dates],
    }), out)
    atomic_json(out.with_suffix(".json"), dict(
        source=CAL_URL, raw_sha256=sha, file_sha256=file_sha256(out), recorded_at=utc_now(),
        rows=len(dates), first=str(dates[0]), last=str(dates[-1]),
        manually_added=[str(correction)] if missing else [],
    ))
    return out


def aliases_for(master):
    cols = ["security_id", "symbol", "venue", "board", "list_at", "delist_at", "recorded_at", "available_at"]
    a = master[cols].rename(columns={"symbol": "code", "list_at": "effective_from", "delist_at": "effective_to"})
    return a.assign(vendor="exchange")


def master_rows(frame, source, venue, status, provenance):
    if frame.empty:
        return pd.DataFrame()
    columns = {
        "code": ("证券代码", "公司代码", "A股代码"),
        "name": ("证券简称", "公司简称", "A股简称"),
        "list_at": ("上市日期", "A股上市日期"),
    }
    selected = {field: next((c for c in candidates if c in frame), None) for field, candidates in columns.items()}
    if any(c is None for c in selected.values()):
        raise ValueError(f"unexpected {source} columns: {list(frame.columns)}")
    out = frame[list(selected.values())].rename(columns={c: f for f, c in selected.items()}).copy()
    out["code"] = out["code"].astype(str).str.removesuffix(".0").str.zfill(6)
    out = out.loc[out["code"].str.fullmatch(r"\d{6}")].copy()
    out["symbol"] = out["code"] + "." + venue
    out["board"] = out["symbol"].map(board_for)
    out = out[out["board"].notna()].copy()
    out["venue"] = venue
    out["status"] = status
    out["security_type"] = "A_share"
    out["security_id"] = venue + ":" + out["code"]
    out["vendor_list_date"] = pd.to_datetime(out["list_at"], errors="coerce")
    out["list_at"] = out["vendor_list_date"]
    if venue == "BJ":
        out["list_at"] = out["list_at"].clip(lower=pd.Timestamp(BJ_OPEN))
    out["delist_at"] = pd.to_datetime(frame.loc[out.index, "终止上市日期"], errors="coerce") if (
        status == "delisted" and "终止上市日期" in frame
    ) else pd.NaT
    # SSE response uses a suspension column label, so preserve it as unclassified evidence.
    vendor_status_date = next((x for x in ("暂停上市日期", "终止上市日期") if x in frame), None)
    out["vendor_status_date"] = pd.to_datetime(frame.loc[out.index, vendor_status_date], errors="coerce") if vendor_status_date else pd.NaT
    out["available_at"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["recorded_at"] = pd.Timestamp(provenance["recorded_at"])
    out["provider"] = source
    out["source_request_id"] = provenance["id"]
    out["content_hash"] = provenance["id"]
    out["evidence_level"] = "latest_history"
    out["schema_version"] = 2
    return out


def discover(root, prior=None):
    """Capture the exchange responses used by each SDK call, then publish one roster."""
    original = requests.Session.request
    parts, results = [], []
    prior_results = {}
    prior_rows = pd.DataFrame()
    if prior is not None:
        old = json.loads((prior / "manifest.json").read_text(encoding="utf-8"))
        prior_results = {r["endpoint"]: r for r in old["sources"] if r["status"] == "observed"}
        prior_rows = pd.read_parquet(prior / "source_rows.parquet")
    for name, func, kwargs, venue, status in MASTER_TASKS:
        if name in prior_results:
            parts.append(prior_rows[prior_rows["provider"].eq(name)])
            results.append(prior_results[name])
            continue
        captured = []

        def request(self, method, url, **options):
            if options.get("timeout") is None:
                options["timeout"] = (10, 40)
            result = original(self, method, url, **options)
            sha, _ = save_bytes(root, name, "security_master", result.content, "bin")
            captured.append({"url": url, "http_status": result.status_code, "sha256": sha})
            result.raise_for_status()
            return result

        attempt = {"endpoint": name, "arguments": kwargs, "recorded_at": utc_now(), "responses": captured}
        try:
            with patch.object(requests.Session, "request", request):
                df = func(**kwargs)
            attempt["id"] = hashlib.sha256(json.dumps(captured, sort_keys=True).encode()).hexdigest()
            part = master_rows(df, name, venue, status, attempt)
            parts.append(part)
            attempt.update(status="observed" if len(df) else "empty_unverified", returned=len(df), a_shares=len(part))
        except (requests.RequestException, KeyError, ValueError, OSError) as exc:
            attempt.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:180]}")
        results.append(attempt)
        print(name, attempt["status"], attempt.get("a_shares", 0), flush=True)
    if not any(not x.empty for x in parts):
        atomic_json(root / "roster" / "last_attempt.json", results)
        raise RuntimeError("no exchange roster was obtained")
    source_rows = pd.concat(parts, ignore_index=True)
    # Retain both listings and delistings in source_rows when a code occurs in several records.
    conflict = source_rows.groupby("security_id")["list_at"].nunique().gt(1)
    source_rows["identity_conflict"] = source_rows["security_id"].isin(conflict[conflict].index)
    master = (source_rows.assign(_rank=source_rows["status"].map({"listed": 0, "suspended": 1, "delisted": 2}))
              .sort_values(["_rank", "security_id"], kind="stable").drop_duplicates("security_id")
              .drop(columns="_rank").sort_values("security_id", kind="stable"))
    rid = "roster_" + hashlib.sha256(json.dumps([r.get("id") for r in results]).encode()).hexdigest()[:16]
    out = root / "roster" / rid
    if not (out / "manifest.json").exists():
        save_frame(source_rows, out / "source_rows.parquet")
        save_frame(master, out / "security_master.parquet")
        alias = aliases_for(master)
        mapping_record = {}
        try:
            response = requests.get(BJ_MAP_URL, timeout=(8, 15))
            sha, _ = save_bytes(root, "bse", "security_alias", response.content, "html")
            mapping_record = {"url": BJ_MAP_URL, "http_status": response.status_code, "sha256": sha}
            response.raise_for_status()
            mapping, = [t for t in pd.read_html(BytesIO(response.content)) if {"旧代码", "新代码"}.issubset(t.columns)]
            old = mapping["旧代码"].astype(str).str.zfill(6) + ".BJ"
            new = mapping["新代码"].astype(str).str.zfill(6) + ".BJ"
            pairs = dict(zip(new, old))
            if len(pairs) != len(mapping) or len(set(old)) != len(mapping):
                raise ValueError("ambiguous BSE mapping")
            matches = alias[alias["code"].isin(pairs)].copy()
            matches["code"] = matches["code"].map(pairs)
            # shortcut: exact code effective dates require exchange notices per alias.
            matches["effective_to"] = pd.NaT
            alias = pd.concat([alias, matches], ignore_index=True)
            mapping_record["matches"] = len(matches)
        except (requests.RequestException, ValueError, ImportError) as exc:
            mapping_record["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        save_frame(alias, out / "security_alias.parquet")
        atomic_json(out / "manifest.json", dict(
            release=rid, created_at=utc_now(), status="incomplete", sources=results,
            rows=len(master), identity_conflicts=int(conflict.sum()), bse_alias_map=mapping_record,
            files={f.name: file_sha256(f) for f in out.glob("*.parquet")},
            limitations=["Exchange snapshots do not prove complete historical membership or PIT.",
                         "BSE historical delisting roster and exact alias effective dates are unresolved.",
                         "SSE vendor status date is retained separately from legal delisting date."],
        ))
    print(out, flush=True)
    return out


def supplement_bse(root, prior, evidence):
    """Add individually verified BSE termination dates and a small alias supplement."""
    original = json.loads((prior / "manifest.json").read_text(encoding="utf-8"))
    e = pd.read_csv(evidence, dtype={"symbol": str, "old_code": str})
    checksum = file_sha256(evidence)
    new_id = "roster_" + hashlib.sha256(f"{original['release']}:{checksum}".encode()).hexdigest()[:16]
    out = root / "roster" / new_id
    if (out / "manifest.json").exists():
        print(out, flush=True)
        return out
    master = pd.read_parquet(prior / "security_master.parquet")
    source_rows = pd.read_parquet(prior / "source_rows.parquet")
    alias = pd.read_parquet(prior / "security_alias.parquet")
    if e["symbol"].duplicated().any() or e["old_code"].dropna().duplicated().any():
        raise ValueError("ambiguous manual BSE evidence")
    additions = e[e["delist_at"].notna()].copy()
    if set(additions["symbol"]) & set(master["symbol"]):
        raise ValueError("manual termination record conflicts with exchange roster")
    additions["list_at"] = pd.to_datetime(additions["list_at"], errors="raise")
    additions["delist_at"] = pd.to_datetime(additions["delist_at"], errors="raise")
    additions["code"] = additions["symbol"].str[:6]
    additions["security_id"] = "BJ:" + additions["code"]
    additions["vendor_list_date"] = additions["list_at"]
    additions["vendor_status_date"] = additions["delist_at"]
    additions = additions.assign(
        board="beijing", venue="BJ", status="delisted", security_type="A_share",
        available_at=pd.Series(pd.NaT, index=additions.index, dtype="datetime64[ns, UTC]"),
        recorded_at=pd.Timestamp(utc_now()), provider="bse_issuer_announcements",
        source_request_id=checksum, content_hash=checksum, evidence_level="latest_history",
        schema_version=2, identity_conflict=False,
    ).drop(columns=["old_code", "switch_at"])
    master = pd.concat([master, additions], ignore_index=True).sort_values("security_id", kind="stable")
    source_rows = pd.concat([source_rows, additions], ignore_index=True)
    alias = pd.concat([alias, aliases_for(additions)], ignore_index=True)
    for col in ("effective_from", "effective_to"):
        alias[col] = pd.to_datetime(alias[col]).astype("datetime64[ns]")
    for row in e[e["old_code"].notna()].itertuples():
        matching = alias["code"].eq(row.symbol)
        if matching.sum() != 1:
            raise ValueError(f"cannot resolve BSE code migration {row.symbol}")
        older = alias[matching].copy()
        switch = pd.Timestamp(row.switch_at)
        if not older["effective_from"].lt(switch).all():
            raise ValueError("code migration predates listing")
        older["code"] = row.old_code
        older.loc[:, "effective_to"] = switch
        alias.loc[matching, "effective_from"] = switch
        alias = pd.concat([alias, older], ignore_index=True)
    save_frame(master, out / "security_master.parquet")
    save_frame(source_rows, out / "source_rows.parquet")
    save_frame(alias, out / "security_alias.parquet")
    atomic_json(out / "manifest.json", {
        **original, "release": new_id, "created_at": utc_now(), "rows": len(master),
        "prior": original["release"], "bse_evidence_sha256": checksum,
        "bse_added_delistings": len(additions), "bse_added_aliases": int(e["old_code"].notna().sum()),
        "files": {f.name: file_sha256(f) for f in out.glob("*.parquet")},
    })
    print(out, flush=True)
    return out


def release_manifest(root, release, tmp, datasets, **meta):
    final = root / "silver" / release
    files = {p.relative_to(tmp).as_posix(): file_sha256(p) for p in sorted(tmp.rglob("*.parquet"))}
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        # Recover a publish interrupted after the atomic directory rename.
        existing = {p.relative_to(final).as_posix(): file_sha256(p) for p in sorted(final.rglob("*.parquet"))}
        if existing != files:
            raise ValueError(f"unregistered release directory has different content: {final}")
    else:
        tmp.replace(final)
    atomic_json(root / "manifests" / f"{release}.json", dict(
        release=release, schema_version=2, created_at=utc_now(), evidence_level="latest_history",
        datasets=datasets, files=files, **meta,
    ))
    print(f"published {release}", flush=True)


def bridge(root):
    source = Path("data/akshare_580_daily")
    inputs = {name: source / f"daily_{adjust}" / "daily.parquet" for name, adjust in [
        ("daily", "raw"), ("daily_hfq", "hfq"),
    ]}
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    release = f"bridge580_{hashes['daily'][:8]}_{hashes['daily_hfq'][:8]}"
    if (root / "manifests" / f"{release}.json").exists():
        print(release, flush=True)
        return
    tmp = root / "silver" / f".{release}.{uuid4().hex}.partial"
    counts, raw_paths, keys = {}, {}, {}
    recorded = utc_now()
    for dataset, path in inputs.items():
        raw = root / "raw" / "sina_akshare_cache" / dataset / hashes[dataset] / "response.parquet"
        raw.parent.mkdir(parents=True, exist_ok=True)
        if not raw.exists():
            copy = raw.with_suffix(".partial")
            shutil.copyfile(path, copy)
            if file_sha256(copy) != hashes[dataset]:
                raise ValueError("source changed while freezing bridge inputs")
            copy.replace(raw)
        raw_paths[dataset] = raw.relative_to(root).as_posix()
        original = pd.read_parquet(raw, columns=["symbol", "date"])
        if original.duplicated().any():
            raise ValueError(f"duplicate bridge keys in {raw}")
        keys[dataset] = original
        counts[dataset] = len(original)
        if dataset == "daily":
            coverage = original.groupby("symbol")["date"].agg(first_observed="min", last_observed="max").reset_index()
        for chunk, batch in enumerate(pq.ParquetFile(raw).iter_batches(batch_size=150_000)):
            d = normalize_bars(batch.to_pandas(), adjustment="hfq" if dataset == "daily_hfq" else "raw",
                               provider="sina_akshare_cache", request_id=hashes[dataset],
                               content_hash=hashes[dataset], recorded_at=recorded)
            write_daily_chunk(tmp / dataset, d, chunk)
    if not keys["daily"].equals(keys["daily_hfq"]):
        raise ValueError("raw/hfq bridge keys differ")
    master = coverage.assign(
        symbol=coverage["symbol"].map(canonical_symbol),
        board=coverage["symbol"].map(board_for), recorded_at=pd.Timestamp(recorded),
        available_at=pd.NaT, list_at=pd.NaT, delist_at=pd.NaT,
        provider="sina_akshare_cache", evidence_level="latest_history", schema_version=2,
    )
    master["venue"] = master["symbol"].str[-2:]
    master["security_id"] = master["venue"] + ":" + master["symbol"].str[:6]
    save_frame(master, tmp / "security_master" / "part.parquet")
    save_frame(aliases_for(master), tmp / "security_alias" / "part.parquet")
    release_manifest(
        root, release, tmp, ["daily", "daily_hfq", "security_master", "security_alias"],
        quality_level="Q0", status="research_bridge", counts=counts, securities=len(master),
        raw_sha256=hashes, raw_paths=raw_paths, limitations=[
            "Fixed historical 580-stock pool; inception and historical membership are unverified.",
            "Original AKShare SDK applies forward fill during its raw quote and share-capital merge.",
            "Original response capture dates and adjustment revisions are unknown.",
        ],
    )


def freeze_local_evidence(root):
    """Preserve local vendor files as supplied, with explicit vintage limitations."""
    paths = {
        "financial_performance": Path("data/akshare_580_daily/fin_indicators/yjbb_raw.parquet"),
        "financial_balance_sheet": Path("data/akshare_580_daily/fin_indicators/zcfz_raw.parquet"),
        "industry_membership": Path("StockClassifyUse_stock.xls"),
    }
    copied = {}
    for name, path in paths.items():
        digest = file_sha256(path)
        target = root / "raw" / "local_vendor_cache" / name / digest / ("response" + path.suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            tmp = target.with_name(f"{target.name}.{uuid4().hex}.partial")
            shutil.copyfile(path, tmp)
            if file_sha256(tmp) != digest:
                raise ValueError(f"source changed while copying {path}")
            tmp.replace(target)
        if file_sha256(target) != digest:
            raise ValueError(f"archived evidence hash mismatch: {target}")
        copied[name] = dict(
            original=path.as_posix(), archived=target.relative_to(root).as_posix(),
            sha256=digest, bytes=target.stat().st_size,
            rows=pq.ParquetFile(target).metadata.num_rows if target.suffix == ".parquet" else None,
        )
    out = root / "evidence" / "local_vendor_cache.json"
    if not out.exists():
        atomic_json(out, dict(
            recorded_at=utc_now(), files=copied, evidence_level="latest_history",
            limitations=["Original retrieval and vendor revision history are unknown.",
                         "Financial announcement date alone does not establish historical availability.",
                         "Industry effective dates and provider update timestamps are evaluated downstream."],
        ))
    elif json.loads(out.read_text(encoding="utf-8"))["files"] != copied:
        raise ValueError("existing evidence manifest differs; freeze changed inputs as a distinct evidence release")
    print(out, flush=True)


def publish_calendar(root):
    path = root / "calendar" / "sina_trade_dates.parquet"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if file_sha256(path) != meta["file_sha256"]:
        raise ValueError("calendar manifest hash mismatch")
    release = "calendar_sina_" + meta["file_sha256"][:16]
    if (root / "manifests" / f"{release}.json").exists():
        print(release, flush=True)
        return
    tmp = root / "silver" / f".{release}.{uuid4().hex}.partial"
    (tmp / "calendar").mkdir(parents=True)
    shutil.copyfile(path, tmp / "calendar" / "part.parquet")
    release_manifest(root, release, tmp, ["calendar"], quality_level="Q0", status="vendor_calendar",
                     calendar=meta, limitations=["Vendor calendar is not a complete exchange-notice archive."])


def publish_local_evidence(root, roster, industry, snapshot):
    """Publish reported figures and vendor industry timestamps for offline inspection."""
    local = json.loads((root / "evidence" / "local_vendor_cache.json").read_text(encoding="utf-8"))
    roster_meta = json.loads((roster / "manifest.json").read_text(encoding="utf-8"))
    industry_meta = json.loads((industry / "manifest.json").read_text(encoding="utf-8"))
    inputs = {name: root / item["archived"] for name, item in local["files"].items()}
    for name, path in inputs.items():
        if file_sha256(path) != local["files"][name]["sha256"]:
            raise ValueError(f"archived evidence hash mismatch: {name}")
    alias_path = roster / "security_alias.parquet"
    alias_sha = file_sha256(alias_path)
    if alias_sha != roster_meta["files"]["security_alias.parquet"]:
        raise ValueError("roster alias hash mismatch")
    for name in ("industry_events", "industry_asof"):
        inputs[name] = industry / f"{name}.parquet"
    hashes = {name: file_sha256(path) for name, path in inputs.items()}
    hashes["industry_snapshot_manifest"] = file_sha256(snapshot / "manifest.json")
    if (hashes["industry_membership"] != industry_meta["source_sha256"]
            or hashes["industry_snapshot_manifest"] != industry_meta["snapshot_sha256"]):
        raise ValueError("industry artifact lineage does not match archived XLS")
    hashes["industry_extract_manifest"] = file_sha256(industry / "manifest.json")
    hashes["security_alias"] = alias_sha
    release = "local_evidence_" + hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()[:16]
    if (root / "manifests" / f"{release}.json").exists():
        print(release, flush=True)
        return
    tmp = root / "silver" / f".{release}.{uuid4().hex}.partial"
    aliases = pd.read_parquet(alias_path)
    lookup = aliases[["code", "security_id", "venue", "board"]].copy()
    lookup["source_code"] = lookup["code"].str[:6]
    ambiguous = lookup.groupby("source_code")["security_id"].transform("nunique").gt(1)
    bare_lookup = lookup.loc[~ambiguous].drop_duplicates("source_code").rename(columns={"code": "symbol"})
    recorded = pd.Timestamp(local["recorded_at"])
    counts, diagnostics = {}, {}
    for name in ("financial_performance", "financial_balance_sheet", "industry_events", "industry_asof"):
        d = pd.read_parquet(inputs[name])
        if name.startswith("financial"):
            d["source_code"] = d.pop("symbol").astype(str).str.zfill(6)
            d["period_end"] = pd.to_datetime(d["report_date"]).dt.date
            d["announcement_date"] = pd.to_datetime(d["ann_date"]).dt.date
            d["provider"] = "eastmoney_akshare_local_cache"
            diagnostics[name] = {
                "missing_announcement_date": int(d["ann_date"].isna().sum()),
                "announcement_before_period_end": int(d["ann_date"].lt(d["report_date"]).sum()),
            }
            d = d.merge(bare_lookup, on="source_code", how="left", validate="many_to_one")
        elif name == "industry_events":
            if len(d) != industry_meta["event_rows"]:
                raise ValueError("industry event count mismatch")
            d["source_code"] = d["code"]
            d["effective_date"] = d["effective_at"].dt.date
            d["vendor_update_date"] = d["vendor_updated_at"].dt.date
            d = d.merge(bare_lookup, on="source_code", how="left", validate="many_to_one")
        else:
            d["source_code"] = d["code"]
            d["symbol"] = d["symbol"].map(canonical_symbol)
            d["decision_date"] = d["decision_at"].dt.date
            d = d.merge(lookup.drop(columns="source_code").rename(columns={"code": "symbol"}).drop_duplicates(),
                        on="symbol", how="left", validate="many_to_one")
        if name.startswith("industry"):
            d = d.rename(columns={"available_at": "availability_proxy_at"})
            d["provider"] = "shenwan_local_extract"
        d["available_at"] = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]")
        d["recorded_at"] = recorded
        d["content_hash"] = hashes[name]
        d["evidence_level"] = "latest_history"
        d["schema_version"] = 2
        counts[name] = len(d)
        diagnostics.setdefault(name, {})["unresolved_security_rows"] = int(d["security_id"].isna().sum())
        save_frame(d, tmp / name / "part.parquet")
    (tmp / "security_alias").mkdir(parents=True)
    shutil.copyfile(alias_path, tmp / "security_alias" / "part.parquet")
    release_manifest(
        root, release, tmp, [*counts, "security_alias"], quality_level="Q0", status="local_evidence",
        counts=counts, diagnostics=diagnostics, source_roster=roster_meta["release"], source_sha256=hashes,
        date_semantics={
            "financial_performance": "period_end by default; announcement_date is the vendor-supplied date",
            "financial_balance_sheet": "period_end by default; announcement_date is the vendor-supplied date",
            "industry_events": "effective_date by default; vendor_update_date is provider metadata",
            "industry_asof": "decision_date in the existing fixed-580 diagnostic extract",
        },
        limitations=["Vendor-supplied financial announcement dates do not prove availability or revisions.",
                     "Industry availability_proxy_at is a retrospective estimate, not verified availability.",
                     "Source records without an unambiguous roster identity retain their original code and null identity."],
    )


def connect(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "catalog.sqlite", timeout=15)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS ingest_job (
        request_id TEXT PRIMARY KEY, dataset TEXT NOT NULL, provider TEXT NOT NULL,
        security_id TEXT NOT NULL, start_at TEXT NOT NULL, end_at TEXT NOT NULL,
        params_json TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL,
        response_sha256 TEXT, rows_count INTEGER, first_event_at TEXT, last_event_at TEXT,
        checked_at TEXT, error_class TEXT, missing_sessions INTEGER
    )""")
    if "staged_sha256" not in {col[1] for col in db.execute("PRAGMA table_info(ingest_job)")}:
        db.execute("ALTER TABLE ingest_job ADD COLUMN staged_sha256 TEXT")
    return db


def task_for(row, cutoff, roster_id):
    start = str(row.list_at.date()) if pd.notna(row.list_at) else "1990-12-19"
    end = str(row.delist_at.date()) if pd.notna(row.delist_at) else cutoff
    end = min(end, cutoff)
    request = dict(security_id=row.security_id, symbol=row.symbol, start=start, end=end)
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(), dict(request, roster=roster_id)


def _job_state(db, job_id, payload, status, attempts, **fields):
    db.execute("""INSERT OR REPLACE INTO ingest_job
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
        job_id, "daily", "sina", payload["security_id"], payload["start"], payload["end"],
        json.dumps(payload, sort_keys=True), status, attempts,
        fields.get("sha"), fields.get("rows"), fields.get("first"), fields.get("last"),
        utc_now(), fields.get("error"), fields.get("missing"), fields.get("staged_sha256"),
    ))
    db.commit()


def fetch(root, roster, cutoff, symbols, workers, max_requests, delay, publish_when_done=False):
    roster = Path(roster)
    rm = json.loads((roster / "manifest.json").read_text(encoding="utf-8"))
    master = pd.read_parquet(roster / "security_master.parquet")
    if symbols:
        wanted = {canonical_symbol(s) for s in symbols}
        master = master[master["symbol"].isin(wanted)]
        if wanted != set(master["symbol"]):
            raise ValueError("requested symbol missing from roster")
    if not 1 <= workers <= 2 or delay < 0.5:
        raise ValueError("start at one or two workers with at least 0.5 seconds between requests")
    pause_file = root / "provider_pauses" / "sina.json"
    if pause_file.exists():
        pause = json.loads(pause_file.read_text(encoding="utf-8"))
        if datetime.fromisoformat(pause["earliest_retry_at"]) > datetime.now(timezone.utc):
            raise RuntimeError(f"Sina paused until {pause['earliest_retry_at']}")
    calendar_file = root / "calendar" / "sina_trade_dates.parquet"
    sessions = sorted(pd.read_parquet(calendar_file)["trade_date"])
    if date.fromisoformat(cutoff) not in sessions:
        raise ValueError("cutoff must be a known market session")
    staged = root / "staging" / cutoff
    tasks = [task_for(r, cutoff, rm["release"]) for r in master.itertuples()]
    tasks = [t for t in tasks if t[1]["start"] <= t[1]["end"]]
    with connect(root) as db:
        states = {j: (s, n, sha, staged_sha) for j, s, n, sha, staged_sha in db.execute(
            "SELECT request_id,status,attempts,response_sha256,staged_sha256 FROM ingest_job"
        )}
        pending = []
        for jid, p in tasks:
            state, attempts, sha, staged_sha = states.get(jid, ("PENDING", 0, None, None))
            raw = root / "raw" / "sina" / "daily" / str(sha) / "response.js"
            staged_path = staged / f"{jid}.parquet"
            if (state == "DECODED" and raw.is_file() and file_sha256(raw) == sha
                    and staged_path.is_file() and file_sha256(staged_path) == staged_sha):
                continue
            if state == "DECODED" and not staged_sha and raw.is_file() and file_sha256(raw) == sha and staged_path.is_file():
                # One-time migration of the initial checked sentinels.
                db.execute("UPDATE ingest_job SET staged_sha256=? WHERE request_id=?", (file_sha256(staged_path), jid))
                continue
            if state != "UNAVAILABLE":
                reusable = raw if raw.is_file() and file_sha256(raw) == sha and state == "DECODED" else None
                pending.append((jid, p, attempts, reusable))
        db.commit()
        if max_requests is not None:
            pending = pending[:max_requests]
        gate = Lock()
        next_request = 0.0
        stop = False

        def run(task):
            nonlocal next_request, stop
            jid, p, previous, reusable = task
            code, venue = p["symbol"].split(".")
            url = SINA_URL.format(venue.lower() + code)
            raw_sha = None
            for retry in range(3):
                try:
                    if reusable is None:
                        with gate:
                            if stop:
                                return task, "PENDING", previous + retry, {"error": "provider paused"}
                            wait = next_request - time.monotonic()
                            if wait > 0:
                                time.sleep(wait)
                            next_request = time.monotonic() + delay
                        response = requests.get(url, timeout=(8, 20))
                        raw_sha, _ = save_bytes(root, "sina", "daily", response.content, "js")
                        if response.status_code in (403, 429):
                            wait = response.headers.get("Retry-After", "")
                            now = datetime.now(timezone.utc)
                            # A headerless refusal gets a conservative local cooldown.
                            retry_at = now + timedelta(hours=1)
                            if wait.isdigit():
                                retry_at = now + timedelta(seconds=int(wait))
                            elif wait:
                                try:
                                    retry_at = max(now, parsedate_to_datetime(wait).astimezone(timezone.utc))
                                except (TypeError, ValueError):
                                    pass
                            with gate:
                                stop = True
                                atomic_json(pause_file, dict(
                                    http_status=response.status_code, received_at=now.isoformat(),
                                    retry_after=wait, earliest_retry_at=retry_at.isoformat(), request_id=jid,
                                ))
                            return task, "FAILED", previous + retry + 1, {
                                "sha": raw_sha, "error": f"HTTP {response.status_code}; earliest retry {retry_at.isoformat()}",
                            }
                        response.raise_for_status()
                        body = response.content
                    else:
                        body = reusable.read_bytes()
                        raw_sha = reusable.parent.name
                    decoded = pd.DataFrame(decode_sina(body))
                    if decoded.empty or "date" not in decoded:
                        return task, "FAILED", previous + retry + 1, {"sha": raw_sha, "error": "empty series; absence unverified"}
                    dates = pd.to_datetime(decoded["date"], utc=True).dt.date
                    lo, hi = date.fromisoformat(p["start"]), date.fromisoformat(p["end"])
                    decoded = decoded[dates.between(lo, hi)].copy()
                    if decoded.empty:
                        return task, "FAILED", previous + retry + 1, {"sha": raw_sha, "error": "no bars in requested lifetime"}
                    decoded["symbol"] = p["symbol"]
                    decoded["security_id"] = p["security_id"]
                    bad = ~valid_ohlcv(decoded) | decoded.duplicated("date", keep=False)
                    if bad.any():
                        save_frame(decoded[bad], root / "quarantine" / "sina" / raw_sha / f"{jid}.parquet")
                        decoded = decoded[~bad]
                        if decoded.empty:
                            return task, "FAILED", previous + retry + 1, {"sha": raw_sha, "error": "all decoded bars quarantined"}
                    d = normalize_bars(decoded, adjustment="raw", provider="sina", request_id=jid,
                                       content_hash=raw_sha, recorded_at=utc_now())
                    d["session_open"] = d["trade_date"].isin(sessions)
                    if not d["session_open"].all():
                        d.loc[~d["session_open"], "quality_status"] = "calendar_disagreement"
                    staged_path = staged / f"{jid}.parquet"
                    save_frame(d, staged_path)
                    observed = set(d.loc[d["traded"], "trade_date"])
                    missing = sum(day not in observed for day in sessions if lo <= day <= hi)
                    return task, "DECODED", previous + retry + 1, dict(
                        sha=raw_sha, rows=len(d), first=str(d["trade_date"].min()),
                        last=str(d["trade_date"].max()), missing=missing,
                        staged_sha256=file_sha256(staged_path),
                        error=f"quarantined {bad.sum()} invalid or duplicate rows" if bad.any() else None,
                    )
                except (ValueError, KeyError) as exc:
                    return task, "FAILED", previous + retry + 1, {"sha": raw_sha, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
                except (requests.RequestException, OSError) as exc:
                    if retry == 2:
                        return task, "FAILED", previous + retry + 1, {"sha": raw_sha, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
                    time.sleep(2 ** retry)
            raise AssertionError("retry loop did not finish")

        print(f"{len(tasks)} scope jobs, {len(pending)} requests queued", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (task, state, n, fields) in enumerate(pool.map(run, pending), start=1):
                jid, p, _, _ = task
                _job_state(db, jid, p, state, n, **fields)
                if i <= 30 or i % 100 == 0 or (state == "FAILED" and i <= 150):
                    print(i, p["symbol"], state, fields, flush=True)
    if publish_when_done:
        publish(root, roster, cutoff)
    else:
        audit(root, roster, cutoff)


def audit(root, roster, cutoff):
    roster = Path(roster)
    rm = json.loads((roster / "manifest.json").read_text(encoding="utf-8"))
    master = pd.read_parquet(roster / "security_master.parquet")
    with connect(root) as db:
        jobs = pd.read_sql_query("SELECT * FROM ingest_job", db)
    ids = [task_for(row, cutoff, rm["release"])[0] for row in master.itertuples()]
    base = master.assign(request_id=ids)
    a = base.merge(jobs.drop(columns=["security_id"]), on="request_id", how="left", validate="one_to_one")
    a["status_request"] = a["status_y"].fillna("PENDING")
    a = a.drop(columns="status_y").rename(columns={"status_x": "status"})
    # Recognize refusal records from the first worker, which predates the pause file.
    limited = a[a["error_class"].str.contains(r"^HTTP (?:403|429); Retry-After=", regex=True, na=False)]
    if len(limited):
        last = limited.sort_values("checked_at").iloc[-1]
        received = datetime.fromisoformat(last["checked_at"])
        wait = last["error_class"].split("Retry-After=", 1)[1]
        retry_at = received + timedelta(seconds=int(wait) if wait.isdigit() else 3600)
        pause_path = root / "provider_pauses" / "sina.json"
        pause = json.loads(pause_path.read_text(encoding="utf-8")) if pause_path.exists() else {}
        if not pause or datetime.fromisoformat(pause["earliest_retry_at"]) < retry_at:
            atomic_json(pause_path, dict(
                http_status=int(last["error_class"].split()[1][:-1]),
                received_at=received.isoformat(), retry_after=wait,
                earliest_retry_at=retry_at.isoformat(), request_id=last["request_id"],
            ))
    out = root / "audits" / rm["release"] / cutoff
    save_frame(a, out / "coverage.parquet")
    summary = dict(
        roster=rm["release"], cutoff=cutoff, count=len(a),
        by_venue_status={f"{v}/{s}": int(n) for (v, s), n in a.groupby(["venue", "status_request"]).size().items()},
        by_listing_status={f"{v}/{s}": int(n) for (v, s), n in a.groupby(["status", "status_request"]).size().items()},
        rows=int(a["rows_count"].sum()), missing_sessions=int(a["missing_sessions"].sum()),
        status="incomplete", complete_historical_coverage=False,
        limitations=["DECODED verifies bar structure, not complete lifecycle coverage.",
                     "Missing sessions are unresolved until halt/status evidence is joined.",
                     "North Exchange delistings and all historical alias intervals are not established."],
    )
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return a, summary


def publish(root, roster, cutoff):
    a, report = audit(root, roster, cutoff)
    a = a[a["status_request"].eq("DECODED")].sort_values("request_id")
    if a.empty:
        raise ValueError("no decoded data to publish")
    staged = root / "staging" / cutoff
    hashes = dict(zip(a["request_id"], a["staged_sha256"]))
    if any(not isinstance(h, str) or len(h) != 64 for h in hashes.values()):
        raise ValueError("staging ledger lacks content hashes; run fetch to check those partitions")
    release = "sina_" + hashlib.sha256(json.dumps(
        [report["roster"], cutoff, hashes], sort_keys=True,
    ).encode()).hexdigest()[:16]
    if (root / "manifests" / f"{release}.json").exists():
        print(release, flush=True)
        return
    tmp = root / "silver" / f".{release}.{uuid4().hex}.partial"
    for chunk, offset in enumerate(range(0, len(a), 100)):
        frames = []
        for row in a.iloc[offset:offset + 100].itertuples():
            raw = root / "raw" / "sina" / "daily" / row.response_sha256 / "response.js"
            if file_sha256(raw) != row.response_sha256:
                raise ValueError(f"bad raw hash for {row.symbol}")
            p = staged / f"{row.request_id}.parquet"
            if file_sha256(p) != hashes[row.request_id]:
                raise ValueError(f"staged data changed for {row.symbol}")
            frames.append(pd.read_parquet(p))
        d = pd.concat(frames, ignore_index=True).sort_values(["security_id", "trade_date"], kind="stable")
        write_daily_chunk(tmp / "daily", d, chunk)
    for name in ("security_master", "security_alias"):
        (tmp / name).mkdir(parents=True)
        shutil.copyfile(Path(roster) / f"{name}.parquet", tmp / name / "part.parquet")
    release_manifest(
        root, release, tmp, ["daily", "security_master", "security_alias"],
        quality_level="Q0", status="incomplete", coverage=report, staged_hashes=hashes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("calendar", "publish-calendar", "bridge", "freeze-local-evidence"):
        subs.add_parser(name)
    evidence = subs.add_parser("publish-local-evidence")
    evidence.add_argument("--roster", type=Path, required=True)
    evidence.add_argument("--industry", type=Path, default=Path("outputs/dataset_v2/industry/shenwan_local"))
    evidence.add_argument("--snapshot", type=Path, default=Path("outputs/dataset_v2/snapshots/BQ_F0_outer"))
    subs.add_parser("discover").add_argument("--prior", type=Path)
    supplement = subs.add_parser("supplement-bse")
    supplement.add_argument("--prior", type=Path, required=True)
    supplement.add_argument("--evidence", type=Path, default=Path("configs/ashare_bse_evidence.csv"))
    for name in ("fetch", "audit", "publish"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--roster", type=Path, required=True)
        cmd.add_argument("--cutoff", required=True)
        if name == "fetch":
            cmd.add_argument("--symbols", nargs="+")
            cmd.add_argument("--workers", type=int, default=2)
            cmd.add_argument("--max-requests", type=int)
            cmd.add_argument("--delay", type=float, default=1.0)
            cmd.add_argument("--publish", dest="publish_when_done", action="store_true")
    query = subs.add_parser("query")
    query.add_argument("--release", required=True)
    query.add_argument("--dataset", default="daily")
    for opt in ("start", "end", "as-of", "date-basis"):
        query.add_argument(f"--{opt}")
    query.add_argument("--pit-mode", default="latest_history")
    query.add_argument("--code-mode", choices=["identity", "effective"], default="identity")
    for opt in ("codes", "security-ids", "security-types", "venues", "boards", "columns"):
        query.add_argument(f"--{opt}", nargs="+")
    query.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "query":
        out = args.pop("out")
        frame, meta = load_dataset(**args)
        if out:
            save_frame(frame, out)
        print(json.dumps(dict(release=meta["release"], rows=len(frame), status=meta["status"])))
        if not out:
            print(frame.head(15).to_string(index=False))
    else:
        {"calendar": calendar, "publish-calendar": publish_calendar, "discover": discover,
         "supplement-bse": supplement_bse, "bridge": bridge,
         "freeze-local-evidence": freeze_local_evidence, "publish-local-evidence": publish_local_evidence, "fetch": fetch,
         "audit": audit, "publish": publish}[command](**args)


if __name__ == "__main__":
    main()
