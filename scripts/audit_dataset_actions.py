"""Reconcile issuer-confirmed cash distributions with local raw and hfq bars."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from replay_dataset_ledger import CALENDAR, HFQ, RAW, raw_quotes, replay


SENTINELS = [
    ("600000.SS", "2024-07-11", "2024-07-17", "2024-07-18", .321, "2024-036",
     "https://news.spdb.com.cn/investor_relation/company_report/202407/P020240710607607691605.pdf"),
    ("600000.SS", "2025-07-10", "2025-07-15", "2025-07-16", .41, "2025-041",
     "https://news.spdb.com.cn/investor_relation/company_report/202507/P020250709652132836194.pdf"),
    ("600000.SS", "2026-07-10", "2026-07-15", "2026-07-16", .42, "2026-021",
     "https://www.spdb.com.cn/today_s_spd/investor_relation/company_report/202607/P020260709599213853816.pdf"),
    ("600088.SS", "2026-07-24", "2026-07-30", "2026-07-31", .022, "12460126",
     "https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/2026/2026-7/2026-07-24/12460126.PDF"),
    ("300286.SZ", "2026-09-04", "2026-09-10", "2026-09-11", .1, "12582894",
     "https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESZ_STOCK/2026/2026-9/2026-09-04/12582894.PDF"),
    ("600980.SS", "2026-09-17", "2026-09-23", "2026-09-24", .055, "12606771",
     "https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/2026/2026-9/2026-09-17/12606771.PDF"),
]


def sentinel_audit(directory, calendar):
    events, audit = [], []
    for symbol, publication, record, ex_date, cash, notice, url in SENTINELS:
        event_day = pd.Timestamp(ex_date)
        week = event_day.to_period("W-FRI")
        stop = calendar[calendar.searchsorted(week.end_time.normalize(), side="right")]
        decision = week.start_time - pd.Timedelta(days=1)
        sessions = calendar[(calendar >= decision - pd.Timedelta(days=5)) & (calendar <= stop)]
        filters = [("symbol", "==", symbol), ("date", ">=", sessions[0]), ("date", "<=", stop)]
        raw, hfq = [pd.read_parquet(p, filters=filters, columns=["date", "symbol", "open", "close"])
                    for p in (RAW, HFQ)]
        pair = raw.merge(hfq, on=["date", "symbol"], suffixes=("_raw", "_hfq"), validate="one_to_one")
        pre = pair[pair.date.lt(event_day)].sort_values("date").iloc[-1]
        post = pair[pair.date.eq(event_day)].iloc[0]
        published = pd.Timestamp(publication)
        available = calendar[calendar.searchsorted(published, side="right")] + pd.Timedelta(hours=9, minutes=30)
        code = symbol.split(".")[0]
        document = (directory / f"{code}_{notice}.pdf").read_bytes()
        if not document.startswith(b"%PDF"):
            raise ValueError(f"not a PDF: {notice}")
        event = dict(date=event_day, symbol=symbol, kind="cash", cash_per_share=cash,
                     pay_at=event_day, event_id=f"{code}_{notice}", record_date=pd.Timestamp(record),
                     published_on=published, available_at=available, source_url=url,
                     available_basis="next_session_open_after_exchange_notice_date",
                     source_sha256=hashlib.sha256(document).hexdigest(), evidence_level="issuer_notice",
                     tax_basis="gross_before_account_specific_tax")
        quotes = raw.assign(can_buy=True, can_sell=True, lot=100)
        target = pd.DataFrame([dict(date=decision, symbol=symbol, weight=.5)])
        base = replay(sessions, quotes, target, fee_bps=0)
        after = replay(sessions, quotes, target, fee_bps=0, actions=pd.DataFrame([event]))
        filled = after["trade_events"].query("filled != 0").filled
        cash_delta = after["daily_nav"].nav.iloc[-1] - base["daily_nav"].nav.iloc[-1]
        if len(filled) != 1 or abs(cash_delta - filled.iloc[0] * cash) >= 1e-6:
            raise ArithmeticError(f"cash distribution mismatch: {notice}")
        events.append(event)
        audit.append(dict(event_id=event["event_id"], ex_date=ex_date,
                          previous_raw_close=pre.close_raw, raw_ex_open=post.open_raw, cash_per_share=cash,
                          raw_open_return=post.open_raw / pre.close_raw - 1,
                          cash_inclusive_open_return=(post.open_raw + cash) / pre.close_raw - 1,
                          hfq_open_return=post.open_hfq / pre.close_hfq - 1,
                          theoretical_ex_reference_return=post.open_raw / (pre.close_raw - cash) - 1,
                          shares=int(filled.iloc[0]), confirmed_gross_cash=cash_delta))
    return pd.DataFrame(events), pd.DataFrame(audit)


def bridge_gaps(root, calendar, events):
    start, end = pd.Timestamp("2017-10-01"), pd.Timestamp("2026-10-31")
    filters = [("date", ">=", start), ("date", "<=", end)]
    raw = pd.read_parquet(RAW, filters=filters, columns=["date", "symbol", "open", "close", "volume"])
    hfq = pd.read_parquet(HFQ, filters=filters, columns=["date", "symbol", "open", "close"])
    quotes = raw_quotes(raw, hfq, calendar, action_proxy=False)
    detected = quotes.loc[quotes.action_unresolved, ["date", "symbol"]].copy()
    affected = []
    for phase in ("validation", "history"):
        pos = pd.read_parquet(root / f"raw_bridge_{phase}/positions.parquet")
        pos = pos[pos.book.eq("long") & pos.cost_bps.eq(10) & pos.shares.gt(0)]
        next_sessions = calendar.searchsorted(pos.trade_date, side="right")
        pos = pos.assign(date=calendar[next_sessions])
        held = pos.merge(detected, on=["date", "symbol"], validate="one_to_one")
        affected.append(held[["date", "symbol", "shares"]].assign(phase=phase))
    affected = pd.concat(affected, ignore_index=True).merge(
        events[["date", "symbol", "event_id"]], on=["date", "symbol"], how="left", validate="many_to_one"
    )
    return detected, affected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/dataset_v2"))
    args = parser.parse_args()
    out = args.root / "action_sentinels"
    cal = pd.DatetimeIndex(pd.read_parquet(CALENDAR).trade_date)
    events, audit = sentinel_audit(out, cal)
    detected, affected = bridge_gaps(args.root, cal, events)
    events.to_parquet(out / "verified_events.parquet", index=False)
    audit.to_csv(out / "raw_hfq_reconciliation.csv", index=False)
    affected.to_parquet(out / "unresolved_held_events.parquet", index=False)
    manifest = dict(evidence_level="issuer_notice_sentinels_only", verified_events=len(events),
                    factor_discontinuity_candidates=len(detected), held_discontinuity_candidates=len(affected),
                    held_candidates_without_sentinel=int(affected.event_id.isna().sum()),
                    limits=["Issuer notices provide payment dates, not precise intraday credit times.",
                            "Factor discontinuities are diagnostics, not classified corporate actions.",
                            "No account-specific dividend tax or auction execution evidence.",
                            "Audited events do not establish coverage for the wider pool."])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(audit.to_string(index=False))
    print(manifest)


if __name__ == "__main__":
    main()
