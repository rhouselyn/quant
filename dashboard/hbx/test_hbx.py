from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import app
import credits
import market
import review_quotes
import sync_market
import usage_report


class HbxTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        db = Path(root.name) / "costs.sqlite3"
        for context in (patch.object(credits, "DB", db), patch.object(app, "LEDGER", db),
                        patch.object(market, "CACHE", Path(root.name) / "market.sqlite3")):
            context.start()
            self.addCleanup(context.stop)

    def test_concurrent_shared_reservations_do_not_overspend(self):
        code = credits.issue(1, 1)[0]
        voucher = credits.digest(code)

        def try_reserve(attempt):
            try:
                credits.reserve(voucher, attempt)
                return attempt
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            reservations = [attempt for attempt in workers.map(try_reserve, ["a", "b"]) if attempt]
        self.assertEqual(len(reservations), 1)
        self.assertEqual(credits.balance(voucher), 0)
        self.assertTrue(credits.settle(voucher, reservations[0], False))
        self.assertFalse(credits.settle(voucher, reservations[0], False))
        self.assertEqual(credits.balance(voucher), 1)
        credits.reserve(voucher, "successful")
        credits.settle(voucher, "successful", True)
        self.assertEqual(credits.balance(voucher), 0)
        self.assertTrue(credits.revoke(code))
        self.assertIsNone(credits.balance(voucher))
        with self.assertRaises(ValueError):
            credits.reserve(voucher, "revoked")

    def test_devices_share_balances_and_can_switch_codes(self):
        client = app.app.test_client()
        other = app.app.test_client()
        code = credits.issue(1, 1)[0]
        for device in (client, other):
            activated = device.post("/hbx/api/redeem", json={"code": code})
            self.assertEqual(activated.json, {"balance": 1, "voucher_suffix": code[-4:]})
            self.assertIn("HttpOnly", activated.headers["Set-Cookie"])
        with patch.dict(app.os.environ, {"DEEPSEEK_API_KEY": "test"}):
            with (
                patch.object(app, "snapshot", return_value={}),
                patch.object(app, "explain", side_effect=ValueError("model timeout")),
            ):
                failed = client.post("/hbx/api/analyze", json={"code": "300324"})
            self.assertEqual(failed.json["balance"], 1)
            self.assertEqual(other.get("/hbx/api/wallet").json["balance"], 1)
            self.assertEqual(failed.json["analysis_error"], "model timeout")
            with (
                patch.object(app, "snapshot", return_value={}),
                patch.object(app, "explain", return_value={"event": "测试"}),
            ):
                success = other.post("/hbx/api/analyze", json={"code": "300324"})
            self.assertEqual(success.json["balance"], 0)
            self.assertEqual(client.get("/hbx/api/wallet").json["balance"], 0)
            self.assertEqual(client.post("/hbx/api/analyze", json={"code": "300324"}).status_code, 409)
        alternate = credits.issue(5, 1)[0]
        self.assertEqual(client.post("/hbx/api/redeem", json={"code": alternate}).json["balance"], 5)
        self.assertEqual(other.get("/hbx/api/wallet").json["balance"], 0)
        self.assertEqual(client.post("/hbx/api/redeem", json={"code": code}).json["balance"], 0)
        self.assertEqual(client.get("/hbx/api/costs").status_code, 404)

    def test_migration_preserves_remaining_legacy_credits(self):
        with closing(sqlite3.connect(credits.DB)) as conn, conn:
            conn.executescript("""CREATE TABLE vouchers (
                code TEXT PRIMARY KEY, amount INTEGER, created INTEGER, redeemed_by TEXT, redeemed_at INTEGER,
                revoked_at INTEGER);
                CREATE TABLE wallets (id TEXT PRIMARY KEY, balance INTEGER);
                CREATE TABLE reservations (id TEXT PRIMARY KEY, wallet TEXT, expires INTEGER);
                INSERT INTO wallets VALUES ('legacy',6);
                INSERT INTO reservations VALUES ('in-flight','legacy',100);
                INSERT INTO vouchers VALUES ('old',5,1,'legacy',1,NULL), ('new',5,2,'legacy',2,NULL),
                    ('unused',10,3,NULL,NULL,NULL), ('revoked',1,4,NULL,NULL,4);
            """)
        self.assertEqual(credits.balance("old"), 2)
        self.assertEqual(credits.balance("new"), 5)
        self.assertEqual(credits.balance("unused"), 10)
        self.assertIsNone(credits.balance("revoked"))

    def test_private_report_counts_opens_and_only_settled_debits(self):
        client = app.app.test_client()
        self.assertEqual(client.head("/hbx/").status_code, 200)
        first = client.get("/hbx/").get_data(as_text=True)
        page_view = re.search(r'data-page-view="([0-9a-f]{32})"', first).group(1)
        self.assertEqual(client.get("/hbx/").status_code, 200)
        code = credits.issue(5, 1)[0]
        client.post("/hbx/api/redeem", json={"code": code})
        body = {"code": "300324", "page_view": page_view}
        with patch.dict(app.os.environ, {"DEEPSEEK_API_KEY": "test"}), patch.object(app, "snapshot", return_value={}):
            with patch.object(app, "explain", side_effect=ValueError("model timeout")):
                self.assertIn("analysis_error", client.post("/hbx/api/analyze", json=body).json)
            with patch.object(app, "explain", return_value={"event": "测试"}):
                self.assertEqual(client.post("/hbx/api/analyze", json=body).json["balance"], 4)
                self.assertEqual(client.post("/hbx/api/analyze", json={"code": "300324"}).json["balance"], 3)
        report = usage_report.read_report(credits.DB)
        self.assertEqual((report["page_opens"], report["debits"], report["debits_without_page"]), (2, 2, 1))
        self.assertEqual([row["debits"] for row in report["recent_pages"]], [0, 1])
        self.assertEqual(client.get("/hbx/api/usage").status_code, 404)
        self.assertNotIn(code, usage_report.render_html(report))

    def test_qq_admin_scope_and_duplicate_message(self):
        sender = "A" * 32
        denied = "B" * 32
        admins = credits.DB.parent / "qq-admins.json"
        admins.write_text(json.dumps({"admins": [sender]}), encoding="utf-8")
        with patch.object(credits, "QQ_ADMINS", admins):
            with self.assertRaises(PermissionError):
                credits.issue_from_qq(denied, "message-a", 5)
            code = credits.issue_from_qq(sender, "message-b", 5)
            self.assertIsNone(credits.issue_from_qq(sender, "message-b", 5))
        self.assertEqual(credits.balance(credits.digest(code)), 5)

    def test_atr_uses_exact_bucket_and_low_minus_white_sign(self):
        message = app.atr_comment({"ud": 3.575, "dd": 1.242, "upper": None, "lower": None})
        self.assertIn("最高价在黄线上方，未达到上方乖离档位", message)
        self.assertIn("最低价在白线上方，未达到下方乖离档位", message)

    def test_market_resumes_only_unfinished_codes(self):
        roster = {"000001": {"code": "000001", "symbol": "sz000001"},
                  "600519": {"code": "600519", "symbol": "sh600519"}}
        now = datetime(2026, 12, 4, 19, 25, tzinfo=market.CHINA)
        calls = []
        fail = {"sh600519"}

        def fetch(symbol, _now):
            calls.append(symbol)
            if symbol in fail:
                raise ValueError("temporary failure")
            return market.SOURCE, [("2026-12-04", 10, 11, 9, 10, 100)]

        with patch.object(sync_market, "manifest", return_value="frozen"):
            self.assertEqual(sync_market.sync(now, lambda: roster, fetch), 1)
            self.assertCountEqual(calls, ["sz000001", "sh600519"])
            fail.clear()
            calls.clear()
            self.assertEqual(sync_market.sync(now, lambda: self.fail("roster refetched"), fetch), 0)
            self.assertEqual(calls, ["sh600519"])
            with closing(market.connect()) as conn:
                self.assertEqual(conn.execute("SELECT state FROM sync_runs").fetchone()[0], "done")
        self.assertEqual(market.latest(roster["600519"], now)[0], market.SOURCE)

    def test_akshare_market_and_review_adjustment(self):
        now = datetime(2026, 12, 4, 14, tzinfo=market.CHINA)
        rows = pd.DataFrame({
            "date": pd.to_datetime(["2026-12-03", "2026-12-04"]).astype("datetime64[ns]"),
            "open": [10, 11], "close": [11, 12], "high": [12, 13], "low": [9, 10], "volume": [100, 200],
        })
        with patch("akshare.stock_zh_a_daily_sina", return_value=rows, create=True) as fetch:
            source, bars = market.download("sz000001", now)
        self.assertEqual(fetch.call_args.kwargs["adjust"], "qfq")
        self.assertEqual(source, market.SOURCE)
        self.assertEqual(bars, [("2026-12-03", 10.0, 12.0, 9.0, 11.0, 100.0)])
        factors = pd.DataFrame({"date": ["2026-12-01"], "qfq_factor": [2]})
        with patch("akshare.stock_zh_a_daily_sina", return_value=factors, create=True) as fetch:
            _, adjusted = review_quotes.adjusted_from_review("sz000001", now, rows)
        self.assertEqual(fetch.call_args.kwargs["adjust"], "qfq-factor")
        self.assertEqual(adjusted[0], ("2026-12-03", 5.0, 6.0, 4.5, 5.5, 100.0))


if __name__ == "__main__":
    unittest.main()
