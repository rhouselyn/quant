"""SQLite-backed shared vouchers and credit reservations."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from secrets import token_urlsafe
import os
import sqlite3
from time import time


ROOT = Path(__file__).resolve().parents[2]
DB = Path(os.environ.get("HBX_LEDGER", ROOT / "outputs/hbx/costs.sqlite3"))
AMOUNTS = (1, 5, 10, 20, 50, 100)
QQ_ADMINS = Path(os.environ.get("HBX_QQ_ADMINS", "/opt/hbx/conf/qq-admins.json"))


def digest(text):
    return sha256(text.encode()).hexdigest()


@contextmanager
def database():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS wallets (
                    id TEXT PRIMARY KEY, balance INTEGER NOT NULL CHECK(balance >= 0));
                CREATE TABLE IF NOT EXISTS vouchers (
                    code TEXT PRIMARY KEY, amount INTEGER NOT NULL, created INTEGER NOT NULL,
                    redeemed_by TEXT, redeemed_at INTEGER, revoked_at INTEGER);
                CREATE TABLE IF NOT EXISTS reservations (
                    id TEXT PRIMARY KEY, wallet TEXT NOT NULL, expires INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS voucher_reservations (
                    id TEXT PRIMARY KEY, voucher TEXT NOT NULL, expires INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS voucher_reservation_expiry ON voucher_reservations(voucher, expires);
                CREATE TABLE IF NOT EXISTS qq_issuances (
                    message TEXT PRIMARY KEY, sender TEXT NOT NULL, amount INTEGER NOT NULL,
                    voucher TEXT NOT NULL, created INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS page_views (
                    id TEXT PRIMARY KEY, opened_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS analysis_debits (
                    id TEXT PRIMARY KEY, page_view TEXT, charged_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS analysis_debits_page ON analysis_debits(page_view);
            """)
            if not has_balance(conn):
                conn.execute("BEGIN IMMEDIATE")
                if not has_balance(conn):
                    migrate_balances(conn)
                conn.commit()
            yield conn
    finally:
        conn.close()


def has_balance(conn):
    return any(column["name"] == "balance" for column in conn.execute("PRAGMA table_info(vouchers)"))


def migrate_balances(conn):
    conn.execute("ALTER TABLE vouchers ADD COLUMN balance INTEGER NOT NULL DEFAULT 0 CHECK(balance >= 0)")
    conn.execute("UPDATE vouchers SET balance=amount WHERE redeemed_at IS NULL AND revoked_at IS NULL")
    remaining = dict(conn.execute("""SELECT wallets.id, wallets.balance + count(reservations.id)
        FROM wallets LEFT JOIN reservations ON reservations.wallet=wallets.id GROUP BY wallets.id"""))
    # The legacy wallet pooled multiple codes. Allocate what's left to the newest codes first.
    for row in conn.execute("""SELECT code, amount, redeemed_by FROM vouchers
        WHERE redeemed_at IS NOT NULL AND revoked_at IS NULL ORDER BY redeemed_at DESC, rowid DESC""").fetchall():
        wallet = row["redeemed_by"]
        available = remaining.get(wallet, 0)
        balance = min(available, row["amount"])
        conn.execute("UPDATE vouchers SET balance=? WHERE code=?", (balance, row["code"]))
        remaining[wallet] = available - balance


def issue(amount, count):
    if amount not in AMOUNTS or not 1 <= count <= 100:
        raise ValueError("面额或生成数量无效。")
    codes = [token_urlsafe(18) for _ in range(count)]
    with database() as conn:
        conn.executemany("INSERT INTO vouchers (code,amount,created,balance) VALUES (?,?,?,?)",
                         [(digest(code), amount, int(time()), amount) for code in codes])
    return codes


def revoke(code):
    with database() as conn:
        return bool(conn.execute(
            "UPDATE vouchers SET revoked_at=? WHERE code=? AND revoked_at IS NULL",
            (int(time()), digest(code.strip())),
        ).rowcount)


def issue_from_qq(sender, message, amount):
    if not re.fullmatch(r"[0-9A-F]{32}", sender) or not 1 <= len(message) <= 512 or amount not in AMOUNTS:
        raise ValueError("QQ 发码指令无效。")
    with QQ_ADMINS.open(encoding="utf-8") as stream:
        admins = json.load(stream)["admins"]
    if sender not in admins:
        raise PermissionError("没有 HBX 发码权限。")
    event = digest(f"{sender}:{message}")
    code = token_urlsafe(18)
    now = int(time())
    with database() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT 1 FROM qq_issuances WHERE message=?", (event,)).fetchone()
        if row:
            return None
        conn.execute("INSERT INTO vouchers (code,amount,created,balance) VALUES (?,?,?,?)",
                     (digest(code), amount, now, amount))
        conn.execute("INSERT INTO qq_issuances VALUES (?,?,?,?,?)", (event, sender, amount, digest(code), now))
    return code


def balance(voucher):
    with database() as conn:
        conn.execute("BEGIN IMMEDIATE")
        reap(conn, voucher)
        row = conn.execute("SELECT balance FROM vouchers WHERE code=? AND revoked_at IS NULL", (voucher,)).fetchone()
        return row["balance"] if row else None


def reap(conn, voucher):
    count = conn.execute("DELETE FROM voucher_reservations WHERE voucher=? AND expires<=?",
                         (voucher, int(time()))).rowcount
    if count:
        conn.execute("UPDATE vouchers SET balance=balance+? WHERE code=?", (count, voucher))


def reserve(voucher, attempt):
    with database() as conn:
        conn.execute("BEGIN IMMEDIATE")
        reap(conn, voucher)
        if not conn.execute("""UPDATE vouchers SET balance=balance-1
                WHERE code=? AND revoked_at IS NULL AND balance>0""", (voucher,)).rowcount:
            raise ValueError("兑换码无效、已作废或剩余次数为 0。")
        conn.execute("INSERT INTO voucher_reservations VALUES (?,?,?)", (attempt, voucher, int(time()) + 180))


def record_open(page_view, opened_at):
    with database() as conn:
        conn.execute("INSERT INTO page_views VALUES (?,?)", (page_view, opened_at))


def settle(voucher, attempt, success, page_view=None, charged_at=None):
    with database() as conn:
        row = conn.execute("DELETE FROM voucher_reservations WHERE id=? AND voucher=?", (attempt, voucher))
        if row.rowcount and not success:
            conn.execute("UPDATE vouchers SET balance=balance+1 WHERE code=?", (voucher,))
        if row.rowcount and success and charged_at:
            conn.execute("""INSERT INTO analysis_debits VALUES
                (?, (SELECT id FROM page_views WHERE id=?), ?)""", (attempt, page_view, charged_at))
        return bool(row.rowcount)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="管理员兑换码工具（需要服务器账本的写权限）")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("issue")
    create.add_argument("amount", type=int, choices=AMOUNTS)
    create.add_argument("--count", type=int, choices=range(1, 101), default=1, metavar="1–100")
    cancel = commands.add_parser("revoke")
    cancel.add_argument("code")
    qq = commands.add_parser("issue-qq")
    qq.add_argument("sender")
    qq.add_argument("message")
    qq.add_argument("amount", type=int, choices=AMOUNTS)
    args = parser.parse_args()
    if args.command == "issue":
        print(*issue(args.amount, args.count), sep="\n")
    elif args.command == "issue-qq":
        try:
            code = issue_from_qq(args.sender, args.message, args.amount)
        except PermissionError:
            parser.exit(3)
        if code:
            print(code)
    elif revoke(args.code):
        print("已作废。")
    else:
        parser.exit(1, "兑换码不存在或之前已作废。\n")
