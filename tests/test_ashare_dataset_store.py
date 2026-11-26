from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ashare_dataset as cli
import option_dataset as options
from quant_mvp.dataset_store import load_dataset, normalize_bars, write_daily_chunk


def bars():
    return pd.DataFrame({
        "date": ["2020-01-02", "2020-01-03", "2021-01-04"],
        "symbol": ["600000.SS", "600000.SH", "000001.SZ"],
        "open": [10, 10, 20], "high": [11, 11, 21],
        "low": [9, 9, 19], "close": [10, 10, 20],
        "volume": [100, 0, 200], "amount": [1000, 0, 4000],
    })


def normalize(frame):
    return normalize_bars(frame, adjustment="raw", provider="sina", request_id="fixture",
                          content_hash="fixture", recorded_at="2026-11-13T07:00:00Z")


def test_query_selects_symbol_and_exclusive_dates_with_nullable_status(tmp_path):
    d = normalize(bars())
    root = tmp_path / "silver" / "fixture"
    write_daily_chunk(root / "daily", d, 0)
    alias = pd.DataFrame({"code": ["600000.SH", "000001.SZ"], "security_id": ["SH:600000", "SZ:000001"]})
    cli.save_frame(alias, root / "security_alias" / "part.parquet")
    cli.atomic_json(tmp_path / "manifests" / "fixture.json", {
        "datasets": ["daily", "security_alias"], "evidence_level": "latest_history",
    })
    df, _ = load_dataset(tmp_path, "daily", release="fixture", start="2020-01-02",
                         end="2020-01-03", codes=["600000.SS"], venues=["SH"], boards=["main"])
    assert df["trade_date"].tolist() == [date(2020, 1, 2)]
    assert df["security_id"].tolist() == ["SH:600000"]
    assert df["traded"].tolist() == [True]
    assert df["suspended"].isna().all()
    with pytest.raises(ValueError, match="point-in-time"):
        load_dataset(tmp_path, "daily", release="fixture", as_of="2020-01-02T17:00:00+08:00",
                     pit_mode="reconstructed_pit")
    with pytest.raises(ValueError, match="unknown alias"):
        load_dataset(tmp_path, "daily", release="fixture", codes=["000002.SZ"])


def test_option_backfill_reuses_raw_and_keeps_monthly_series_distinct(tmp_path, monkeypatch):
    day = date(2026, 11, 18)
    cli.save_frame(pd.DataFrame({"trade_date": [day]}),
                   tmp_path / "calendar" / "sina_trade_dates.parquet")
    payload = (
        "期权每日行情表(2026-11-18)\n"
        "合约代码|今收盘|成交量(手)|成交额(万元)\n"
        "CF701C14200|5|1|0.01\n"
        "CF701MSC14200|0|0|0\n"
        "小计|5|1|0.01\n"
    ).encode("utf-8")
    monkeypatch.setattr(options, "request", lambda url: payload)
    options.backfill(tmp_path, day.isoformat(), ["CZCE"], 1, start=day.isoformat())
    release = "options_exchange_20261118_20261118_czce"
    frame, meta = load_dataset(
        tmp_path, "option_daily", release=release, start="2026-11-18", end="2026-11-19",
        codes=["cf2701ms-c-14200.czce"], venues=["CZCE"], columns=["close", "amount_cny"],
    )
    assert frame.to_dict("records") == [{"close": 0.0, "amount_cny": 0.0}]
    assert meta["status"] == "partial"
    assert meta["coverage"]["CZCE"]["missing_sessions"] == []
    assert meta["coverage"]["SSE"]["expected_sessions"] == 1
    cached, _, error = options.fetch_job(tmp_path, "CZCE", "20261118", [day])
    monkeypatch.setattr(options, "request", lambda url: pytest.fail("re-downloaded verified payload"))
    assert error is None
    assert options.fetch_job(tmp_path, "CZCE", "20261118", [day])[0].equals(cached)
    roster, _ = load_dataset(tmp_path, "option_contracts", release=release, venues=["CZCE"])
    assert set(roster["symbol"]) == {"CF2701-C-14200.CZCE", "CF2701MS-C-14200.CZCE"}
    assert roster["first_observed"].tolist() == [day, day]


def test_bar_validation_rejects_invalid_prices_and_duplicate_canonical_keys():
    d = bars()
    d.loc[0, "close"] = 12
    with pytest.raises(ValueError, match="invalid OHLCV"):
        normalize(d)
    d = bars()
    d.loc[1, "date"] = d.loc[0, "date"]
    with pytest.raises(ValueError, match="duplicate security/date"):
        normalize(d)
    assert normalize(bars())["traded"].tolist() == [True, False, True]


def test_source_refusal_pauses_resume_without_request(tmp_path, monkeypatch):
    roster = tmp_path / "roster" / "fixture"
    master = pd.DataFrame({
        "security_id": ["SH:600000"], "symbol": ["600000.SH"], "venue": ["SH"],
        "status": ["listed"], "list_at": pd.to_datetime(["2020-01-02"]), "delist_at": [pd.NaT],
    })
    cli.save_frame(master, roster / "security_master.parquet")
    cli.atomic_json(roster / "manifest.json", {"release": "fixture"})
    cli.save_frame(pd.DataFrame({"trade_date": [date(2020, 1, 2)]}),
                   tmp_path / "calendar" / "sina_trade_dates.parquet")
    requested = []

    def reject(url, **kwargs):
        requested.append(url)
        response = cli.requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = "600"
        response._content = b"rate limited"
        return response

    monkeypatch.setattr(cli.requests, "get", reject)
    args = (tmp_path, roster, "2020-01-02", None, 1, None, 1.0)
    cli.fetch(*args)
    pause = json.loads((tmp_path / "provider_pauses" / "sina.json").read_text("utf-8"))
    assert pause["http_status"] == 429 and pause["retry_after"] == "600"
    with pytest.raises(RuntimeError, match="Sina paused until"):
        cli.fetch(*args)
    assert len(requested) == 1


def test_fetch_resumes_from_verified_payload_after_stage_corruption(tmp_path, monkeypatch):
    roster = tmp_path / "roster" / "fixture"
    master = pd.DataFrame({
        "security_id": ["SH:600000"], "symbol": ["600000.SH"], "venue": ["SH"],
        "status": ["listed"], "list_at": pd.to_datetime(["2020-01-02"]), "delist_at": [pd.NaT],
    })
    cli.save_frame(master, roster / "security_master.parquet")
    cli.atomic_json(roster / "manifest.json", {"release": "fixture"})
    cli.save_frame(pd.DataFrame({"trade_date": [date(2020, 1, 2)]}),
                   tmp_path / "calendar" / "sina_trade_dates.parquet")
    requested = []

    def accept(url, **kwargs):
        requested.append(url)
        response = cli.requests.Response()
        response.status_code = 200
        response._content = b"fixture payload"
        return response

    monkeypatch.setattr(cli.requests, "get", accept)
    monkeypatch.setattr(cli, "decode_sina", lambda body: bars().drop(columns="symbol").iloc[:1].to_dict("records"))
    args = (tmp_path, roster, "2020-01-02", None, 1, None, 1.0)
    cli.fetch(*args)
    cli.fetch(*args)
    staged, = (tmp_path / "staging" / "2020-01-02").glob("*.parquet")
    staged.write_bytes(b"corrupt")
    cli.fetch(*args)
    assert len(requested) == 1
    assert pd.read_parquet(staged)["close_raw"].tolist() == [10.0]


def test_financial_query_distinguishes_period_from_announcement_date(tmp_path):
    root = tmp_path / "silver" / "fixture"
    d = pd.DataFrame({
        "symbol": ["600000.SH", "600000.SH"],
        "period_end": [date(2020, 3, 31), date(2020, 6, 30)],
        "announcement_date": [date(2020, 5, 1), date(2020, 7, 1)],
    })
    cli.save_frame(d, root / "financial_performance" / "part.parquet")
    cli.atomic_json(tmp_path / "manifests" / "fixture.json", {
        "datasets": ["financial_performance"], "evidence_level": "latest_history",
    })
    kwargs = dict(release="fixture", start="2020-04-01", end="2020-07-01", codes=["600000.SS"])
    by_period, _ = load_dataset(tmp_path, "financial_performance", **kwargs)
    by_announcement, _ = load_dataset(
        tmp_path, "financial_performance", **kwargs, date_basis="announcement_date",
    )
    assert by_period["period_end"].tolist() == [date(2020, 6, 30)]
    assert by_announcement["period_end"].tolist() == [date(2020, 3, 31)]
    with pytest.raises(ValueError, match="point-in-time"):
        load_dataset(tmp_path, "financial_performance", **kwargs, pit_mode="observed_vintage",
                     as_of="2020-07-01T00:00:00+08:00")


def test_action_query_distinguishes_ex_date_from_share_listing_and_rejects_pit(tmp_path):
    root = tmp_path / "silver" / "fixture"
    d = pd.DataFrame({"symbol": ["603909.SH"], "ex_date": [date(2019, 9, 30)],
                      "stock_listing_date": [date(2019, 10, 8)], "cash_payment_date": [None]})
    cli.save_frame(d, root / "corporate_actions" / "part.parquet")
    cli.atomic_json(tmp_path / "manifests" / "fixture.json", {
        "datasets": ["corporate_actions"], "evidence_level": "latest_history",
    })
    opts = dict(release="fixture", codes=["603909.SS"], start="2019-10-01", end="2019-10-09")
    by_ex, _ = load_dataset(tmp_path, "corporate_actions", **opts)
    by_listing, _ = load_dataset(tmp_path, "corporate_actions", **opts, date_basis="stock_listing_date")
    assert by_ex.empty
    assert by_listing.ex_date.tolist() == [date(2019, 9, 30)]
    assert by_listing.cash_payment_date.isna().all()
    with pytest.raises(ValueError, match="point-in-time"):
        load_dataset(tmp_path, "corporate_actions", **opts, pit_mode="reconstructed_pit",
                     as_of="2019-10-09T00:00:00+08:00")


def test_linked_history_filters_effective_codes_and_board_at_trade_date(tmp_path):
    original = tmp_path / "silver" / "raw"
    d = bars().assign(date=["2021-04-02", "2021-04-06", "2021-04-06"],
                      symbol=["002001.SZ", "002001.SZ", "000001.SZ"])
    write_daily_chunk(original / "daily", normalize(d), 0)
    parent = tmp_path / "manifests" / "raw.json"
    cli.atomic_json(parent, {"datasets": ["daily"], "evidence_level": "latest_history"})
    release = tmp_path / "silver" / "corrected"
    aliases = pd.DataFrame({
        "code": ["002001.SZ", "002002.SZ", "000001.SZ"],
        "security_id": ["SZ:002001", "SZ:002001", "SZ:000001"],
        "effective_from": pd.to_datetime(["2004-06-25", "2021-04-06", "1991-04-03"]),
        "effective_to": pd.to_datetime(["2021-04-06", None, None]),
        "effective_interval_verified": [True, True, False],
    })
    cli.save_frame(aliases, release / "security_alias" / "part.parquet")
    cli.atomic_json(tmp_path / "manifests" / "corrected.json", {
        "datasets": ["daily", "security_alias"], "evidence_level": "latest_history",
        "dataset_sources": {"daily": {"release": "raw", "manifest_sha256": cli.file_sha256(parent)}},
        "daily_board_schema": "szse_merger_20210406", "effective_alias_scope": "fixture",
    })
    opts = dict(release="corrected", columns=["trade_date", "board"])
    sme, _ = load_dataset(tmp_path, "daily", **opts, boards=["sme"], security_types=["A_share"])
    assert sme.to_dict("records") == [{"trade_date": date(2021, 4, 2), "board": "sme"}]
    main, _ = load_dataset(tmp_path, "daily", **opts, boards=["main"])
    assert main.to_dict("records") == [{"trade_date": date(2021, 4, 6), "board": "main"}] * 2
    strict, _ = load_dataset(tmp_path, "daily", **opts, code_mode="effective", codes=["002002.SZ"])
    assert strict["trade_date"].tolist() == [date(2021, 4, 6)]
    with pytest.raises(ValueError, match="code intervals lack source verification"):
        load_dataset(tmp_path, "daily", **opts, code_mode="effective", codes=["000001.SZ", "002002.SZ"])
    identity, _ = load_dataset(tmp_path, "daily", **opts, codes=["002002.SZ"])
    assert set(identity["trade_date"]) == {date(2021, 4, 2), date(2021, 4, 6)}
    alias, _ = load_dataset(tmp_path, "security_alias", release="corrected", codes=["002002.SZ"])
    assert alias["code"].tolist() == ["002002.SZ"]
    b, _ = load_dataset(tmp_path, "daily", **opts, security_types=["B_share"])
    assert b.empty
    original_result, _ = load_dataset(tmp_path, "daily", release="raw", boards=["main"])
    assert len(original_result) == 3
    overlay = tmp_path / "silver" / "overlay"
    added = normalize(d.iloc[:1].assign(date="2021-04-01"))
    write_daily_chunk(overlay / "daily", added, 0)
    cli.atomic_json(tmp_path / "manifests" / "overlay.json", {
        "datasets": ["daily"], "evidence_level": "latest_history", "dataset_additions": ["daily"],
        "dataset_sources": {"daily": {"release": "raw", "manifest_sha256": cli.file_sha256(parent)}},
    })
    union, _ = load_dataset(tmp_path, "daily", release="overlay", start="2021-04-01", end="2021-04-06",
                            columns=["trade_date"], security_ids=["SZ:002001"])
    assert set(union["trade_date"]) == {date(2021, 4, 1), date(2021, 4, 2)}
    parent.write_text(parent.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid linked"):
        load_dataset(tmp_path, "daily", **opts)
