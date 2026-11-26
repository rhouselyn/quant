"""Immutable Parquet releases for the A-share archive."""
from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


PRICE = ["open", "high", "low", "close"]
_DATE_BASES = {
    "daily": ("trade_date",),
    "daily_hfq": ("trade_date",),
    "calendar": ("trade_date",),
    "option_daily": ("trade_date",),
    "option_contracts": ("first_observed", "last_observed"),
    "financial_performance": ("period_end", "announcement_date"),
    "financial_balance_sheet": ("period_end", "announcement_date"),
    "industry_events": ("effective_date", "vendor_update_date"),
    "industry_asof": ("decision_date",),
    "security_lifecycle": ("effective_date",),
    "corporate_actions": ("ex_date", "record_date", "cash_payment_date", "stock_listing_date", "announcement_date"),
}
DATASETS = set(_DATE_BASES) | {"security_master", "security_alias"}
_PARTITIONS = {"daily", "daily_hfq"}
_OPTION_DATASETS = {"option_daily", "option_contracts"}
_SZ_BOARD_MERGER = date(2021, 4, 6)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def canonical_symbol(symbol):
    match = re.fullmatch(r"(\d{6})\.(SH|SS|SZ|BJ)", str(symbol).upper())
    if match is None:
        raise ValueError(f"invalid exchange-qualified code: {symbol!r}")
    code, venue = match.groups()
    return f"{code}.{'SH' if venue == 'SS' else venue}"


def board_for(symbol):
    code, venue = canonical_symbol(symbol).split(".")
    if venue == "SH":
        if code.startswith("688"):
            return "star"
        if code.startswith(("600", "601", "603", "605")):
            return "main"
    if venue == "SZ":
        if code.startswith(("300", "301", "302")):
            return "chinext"
        if code.startswith(("000", "001", "002", "003")):
            return "main"
    if venue == "BJ" and code.startswith(("920", "4", "8")):
        return "beijing"
    return None


def valid_ohlcv(frame):
    fields = PRICE + ["volume", "amount"]
    d = frame[fields].apply(pd.to_numeric, errors="coerce")
    return (
        np.isfinite(d).all(axis=1)
        & d[PRICE].gt(0).all(axis=1)
        & d[["volume", "amount"]].ge(0).all(axis=1)
        & d["open"].between(d["low"], d["high"])
        & d["close"].between(d["low"], d["high"])
    )


def normalize_bars(frame, *, adjustment, provider, request_id, content_hash, recorded_at):
    """Validate decoded bars. Unavailable quote and status fields stay null."""
    d = frame.copy()
    d["symbol"] = d["symbol"].map(canonical_symbol)
    d["board"] = d["symbol"].map(board_for)
    if d["board"].isna().any():
        raise ValueError("non-A-share or unsupported board in daily data")
    code = d["symbol"].str[:6]
    d["venue"] = d["symbol"].str[-2:]
    if "security_id" not in d:
        d["security_id"] = d["venue"] + ":" + code
    dates = pd.to_datetime(d["date"], utc=True, errors="raise")
    if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("daily bar keys must be civil dates")
    d["trade_date"] = dates.dt.date
    fields = PRICE + ["volume", "amount"]
    for c in fields:
        d[c] = pd.to_numeric(d[c], errors="raise").astype("float64")
    valid = valid_ohlcv(d)
    if not valid.all() or d.duplicated(["security_id", "trade_date"]).any():
        raise ValueError("invalid OHLCV or duplicate security/date")
    d["price_observed"] = True
    d["traded"] = d["volume"].gt(0)
    d["session_open"] = pd.Series(pd.NA, index=d.index, dtype="boolean")
    d["suspended"] = pd.Series(pd.NA, index=d.index, dtype="boolean")
    d["prev_close_raw"] = pd.to_numeric(d.get("prevclose", np.nan), errors="raise")
    d["reference_price"] = np.nan
    d["available_at"] = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]")
    d["recorded_at"] = pd.Timestamp(recorded_at)
    d["provider"] = provider
    d["source_request_id"] = request_id
    d["content_hash"] = content_hash
    d["schema_version"] = 2
    d["evidence_level"] = "latest_history"
    d["quality_status"] = "legacy_sdk" if provider == "sina_akshare_cache" else "vendor_observation"
    suffix = "hfq" if adjustment == "hfq" else "raw"
    d = d.rename(columns={
        **{p: f"{p}_{suffix}" for p in PRICE}, "volume": "volume_shares", "amount": "amount_cny",
    })
    cols = [
        "trade_date", "security_id", "symbol", "venue", "board", *(f"{p}_{suffix}" for p in PRICE),
        "prev_close_raw", "reference_price", "volume_shares", "amount_cny", "price_observed",
        "traded", "session_open", "suspended", "quality_status", "available_at", "recorded_at",
        "provider", "source_request_id", "content_hash", "schema_version", "evidence_level",
    ]
    return d[cols].sort_values(["security_id", "trade_date"], kind="stable")


def write_daily_chunk(path, frame, chunk):
    frame = frame.assign(year=pd.to_datetime(frame["trade_date"]).dt.year.astype("int32"))
    for (venue, year), group in frame.groupby(["venue", "year"], sort=True):
        p = path / f"venue={venue}" / f"year={year}" / f"part-{chunk:05d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(group.drop(columns=["venue", "year"]), preserve_index=False)
        pq.write_table(table, p, compression="zstd", row_group_size=64_000)


def _read_release(root, release):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", release):
        raise ValueError("release must be a published archive identifier")
    manifest = Path(root) / "manifests" / f"{release}.json"
    return json.loads(manifest.read_text(encoding="utf-8"))


def _dataset_path(root, release, manifest, dataset):
    source = manifest.get("dataset_sources", {}).get(dataset)
    if source:
        source_manifest = _read_release(root, source["release"])
        if (file_sha256(root / "manifests" / f"{source['release']}.json") != source["manifest_sha256"]
                or dataset not in source_manifest["datasets"]
                or dataset in source_manifest.get("dataset_sources", {})
                or source_manifest["evidence_level"] != manifest["evidence_level"]):
            raise ValueError(f"invalid linked archive dataset: {dataset}")
        release = source["release"]
    return root / "silver" / release / dataset


def _select_aliases(aliases, symbols):
    selected = aliases[aliases["code"].isin(symbols)]
    unknown = symbols - set(selected["code"])
    if unknown:
        raise ValueError(f"unknown alias in release: {sorted(unknown)}")
    return selected


def load_dataset(
    root, dataset, *, release=None, snapshot_id=None, start=None, end=None, codes=None,
    security_ids=None, venues=None, boards=None, columns=None, as_of=None, pit_mode="latest_history",
    date_basis=None, code_mode="identity", security_types=None,
):
    """Read an explicit release and return the data alongside its provenance."""
    if (release is None) == (snapshot_id is None):
        raise ValueError("specify one archive release identifier")
    if dataset not in DATASETS:
        raise ValueError(f"unknown archive dataset: {dataset}")
    root = Path(root)
    release = release or snapshot_id
    manifest = _read_release(root, release)
    if dataset not in manifest["datasets"]:
        raise ValueError(f"{dataset} is unavailable in {release}")
    if pit_mode not in {"latest_history", "reconstructed_pit", "observed_vintage"}:
        raise ValueError("unknown PIT mode")
    if pit_mode != "latest_history" and as_of is None:
        raise ValueError("PIT mode requires an explicit as_of")
    compatible = {
        "latest_history": {"latest_history", "reconstructed_pit", "observed_vintage"},
        "reconstructed_pit": {"reconstructed_pit", "observed_vintage"},
        "observed_vintage": {"observed_vintage"},
    }
    if manifest["evidence_level"] not in compatible[pit_mode]:
        raise ValueError("release does not provide point-in-time evidence")
    path = _dataset_path(root, release, manifest, dataset)
    table = ds.dataset(path, format="parquet", partitioning="hive")
    if dataset in manifest.get("dataset_additions", []):
        additions = ds.dataset(root / "silver" / release / dataset, format="parquet", partitioning="hive")
        table = ds.dataset([table, additions])
    bases = _DATE_BASES.get(dataset, ())
    if date_basis is not None and date_basis not in bases:
        raise ValueError(f"unsupported date basis for {dataset}: {date_basis}")
    date_col = date_basis or (bases[0] if bases else None)
    start = date.fromisoformat(start) if start is not None else None
    end = date.fromisoformat(end) if end is not None else None
    if start and end and start >= end:
        raise ValueError("start must precede end")
    if date_col is None and (start or end):
        raise ValueError("this table has no date filter; inspect the stored effective intervals")
    filt = None

    def add(expr):
        nonlocal filt
        filt = expr if filt is None else filt & expr

    if start:
        add(ds.field(date_col) >= start)
        if dataset in _PARTITIONS or dataset == "option_daily":
            add(ds.field("year") >= start.year)
    if end:
        add(ds.field(date_col) < end)
        if dataset in _PARTITIONS or dataset == "option_daily":
            last_year = end.year - (end.month == 1 and end.day == 1)
            add(ds.field("year") <= last_year)
    if codes is not None and security_ids is not None:
        raise ValueError("use codes or security_ids")
    if code_mode not in {"identity", "effective"}:
        raise ValueError("unknown code mode")
    if code_mode == "effective" and (not codes or dataset not in _PARTITIONS
                                      or not manifest.get("effective_alias_scope")):
        raise ValueError("effective codes require daily data, codes and verified alias intervals")
    if codes is not None and dataset in _OPTION_DATASETS:
        add(ds.field("symbol").isin([str(code).upper() for code in codes]))
    elif codes is not None:
        symbols = {canonical_symbol(code) for code in codes}
        if "security_alias" in manifest["datasets"]:
            aliases = pq.read_table(_dataset_path(root, release, manifest, "security_alias")).to_pandas()
            selected = _select_aliases(aliases, symbols)
            if selected.groupby("code")["security_id"].nunique().gt(1).any():
                raise ValueError("ambiguous historical alias; query by security_id")
            if dataset == "security_alias":
                add(ds.field("code").isin(sorted(symbols)))
            elif code_mode == "effective":
                unsupported = selected.loc[~selected["effective_interval_verified"], "code"]
                if not unsupported.empty:
                    raise ValueError(f"code intervals lack source verification: {sorted(unsupported.unique())}")
                intervals = None
                for row in selected.itertuples():
                    if pd.isna(row.effective_from):
                        raise ValueError(f"alias has no effective start: {row.code}")
                    match = ((ds.field("security_id") == row.security_id)
                             & (ds.field("trade_date") >= pd.Timestamp(row.effective_from).date()))
                    if pd.notna(row.effective_to):
                        match &= ds.field("trade_date") < pd.Timestamp(row.effective_to).date()
                    intervals = match if intervals is None else intervals | match
                add(intervals)
            else:
                security_ids = selected["security_id"].unique().tolist()
        else:
            add(ds.field("symbol").isin(sorted(symbols)))
    for col, values in [("security_id", security_ids), ("venue", venues)]:
        if values is not None:
            add(ds.field(col).isin(list(values)))
    if security_types is not None:
        if "security_type" in table.schema.names:
            add(ds.field("security_type").isin(list(security_types)))
        elif dataset in _PARTITIONS:
            add(ds.scalar("A_share" in security_types))
        else:
            raise ValueError(f"security type filter is unavailable for {dataset}")
    historical_board = dataset in _PARTITIONS and manifest.get("daily_board_schema") == "szse_merger_20210406"
    if boards is not None:
        boards = list(boards)
        if historical_board:
            symbol = ds.field("symbol")
            sme = ((ds.field("venue") == "SZ") & (symbol >= "002001.SZ")
                   & (symbol <= "004999.SZ") & (ds.field("trade_date") < _SZ_BOARD_MERGER))
            base_boards = [b for b in boards if b != "sme"]
            regular = (ds.field("board").isin(base_boards) & ~sme) if base_boards else ds.scalar(False)
            add(regular | sme if "sme" in boards else regular)
        else:
            add(ds.field("board").isin(boards))
    if as_of is not None:
        if pit_mode == "latest_history":
            raise ValueError("as_of requires a release with explicit PIT evidence")
        timestamp = pd.Timestamp(as_of)
        if timestamp.tzinfo is None:
            raise ValueError("as_of must include a timezone")
        add(ds.field("available_at") <= timestamp)
        if pit_mode == "observed_vintage":
            add(ds.field("recorded_at") <= timestamp)
    scan_cols = columns
    if historical_board and columns is not None and "board" in columns:
        scan_cols = list(dict.fromkeys([*columns, "symbol", "trade_date"]))
    result = table.to_table(filter=filt, columns=scan_cols).to_pandas()
    if historical_board and "board" in result.columns:
        symbol = result["symbol"]
        sme = (symbol.str.endswith(".SZ") & symbol.between("002001.SZ", "004999.SZ")
               & result["trade_date"].lt(_SZ_BOARD_MERGER))
        result.loc[sme, "board"] = "sme"
    if columns is not None:
        result = result.loc[:, columns]
    return result, manifest
