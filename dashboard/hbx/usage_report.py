"""Read the private HBX ledger over SSH and optionally render a local report."""

import argparse
from contextlib import closing
from datetime import datetime
from decimal import Decimal
from html import escape
import json
import sqlite3

from credits import DB
from market import CHINA


def read_report(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        calls = list(conn.execute("SELECT status, low_cny, high_cny FROM calls")) if "calls" in tables else []
        metrics = dict(
            snapshot_at=datetime.now(CHINA).isoformat(timespec="seconds"),
            model_calls=len(calls),
            model_outputs=sum(row["status"] == "已生成" for row in calls),
            cost_low_cny=str(sum((Decimal(row["low_cny"]) for row in calls if row["low_cny"] is not None), Decimal(0))),
            cost_high_cny=str(sum((Decimal(row["high_cny"]) for row in calls if row["high_cny"] is not None), Decimal(0))),
            calls_without_cost=sum(row["low_cny"] is None or row["high_cny"] is None for row in calls),
            tracking_since=None, page_opens=0, debits=0, debits_without_page=0, recent_pages=[],
        )
        if {"page_views", "analysis_debits"} <= tables:
            metrics["page_opens"], metrics["tracking_since"] = conn.execute(
                "SELECT count(*), min(opened_at) FROM page_views"
            ).fetchone()
            metrics["debits"], metrics["debits_without_page"] = conn.execute(
                "SELECT count(*), count(*)-count(page_view) FROM analysis_debits"
            ).fetchone()
            metrics["recent_pages"] = [dict(row) for row in conn.execute("""
                SELECT page_views.opened_at, count(analysis_debits.id) AS debits
                FROM (SELECT id, opened_at, rowid AS sequence FROM page_views
                      ORDER BY rowid DESC LIMIT 50) AS page_views
                LEFT JOIN analysis_debits ON analysis_debits.page_view=page_views.id
                GROUP BY page_views.id ORDER BY page_views.sequence DESC
            """)]
        return metrics


def render_html(report):
    def item(label, value):
        return f"<tr><th scope='row'>{label}</th><td>{escape(str(value))}</td></tr>"

    summary = "".join(item(label, report[key]) for label, key in [
        ("已记录打开次数", "page_opens"), ("已确认扣次", "debits"),
        ("未关联到页面的扣次", "debits_without_page"), ("历史模型调用", "model_calls"),
        ("历史模型成功生成", "model_outputs"),
        ("费用估算下限（元）", "cost_low_cny"), ("费用估算上限（元）", "cost_high_cny"),
        ("费用待核对的调用", "calls_without_cost"),
    ])
    pages = "".join(item(row["opened_at"], row["debits"]) for row in report["recent_pages"])
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HBX 私有用量快照</title>
<style>
body{{max-width:740px;margin:2rem auto;padding:0 16px;font:16px/1.5 system-ui;color:#1c2c39;background:#f6f8fa}}
table{{width:100%;border-collapse:collapse;background:#fff}}th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid #dce5ea}}
td:last-child{{text-align:right;font-variant-numeric:tabular-nums}}p{{color:#465969}}
</style>
<h1>HBX 私有用量快照</h1>
<p>读取时间 {escape(report["snapshot_at"])}。页面与扣次统计自部署后记录，历史模型用量另列。</p>
<table aria-label="用量汇总">{summary}</table>
<h2>最近 50 次打开</h2><p>打开页面扣 0 次。右列是该页面内成功分析的累计扣次。</p>
<table><thead><tr><th scope="col">打开时间</th><th scope="col">累计扣次</th></tr></thead>
<tbody>{pages}</tbody></table></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true")
    args = parser.parse_args()
    report = read_report(DB)
    print(render_html(report) if args.html else json.dumps(report, ensure_ascii=False, indent=2))
