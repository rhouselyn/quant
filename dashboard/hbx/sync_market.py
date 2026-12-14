"""Resume the current day's A-share market download from SQLite checkpoints."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from threading import Lock
from time import monotonic, sleep

from market import CHINA, DATA, SOURCE, build_catalog, connect, download
from review_quotes import fetch_for_review, review_path, review_rows


def manifest(universe, now):
    import akshare

    base = Path(__file__).resolve().parent
    classification = DATA / "sw_file_20" / "classification_audit.csv"
    if not classification.is_file():
        classification = DATA / "universe_full_1893.csv"
    review = review_path(now)
    return json.dumps({
        "source": "AkShare SSE/SZSE/BSE list + AkShare Sina qfq daily",
        "roster": sha256(universe.encode()).hexdigest(),
        "cwd": str(base),
        "python": sys.version,
        "akshare": akshare.__version__,
        "industry_snapshot": sha256(classification.read_bytes()).hexdigest(),
        "review_snapshot": sha256(review.read_bytes()).hexdigest() if review.is_file() else None,
        "files": {name: sha256((base / name).read_bytes()).hexdigest()
                  for name in ("sync_market.py", "market.py", "review_quotes.py")},
    }, sort_keys=True)


def exchange_roster():
    import akshare

    table = akshare.stock_info_a_code_name()
    stocks = build_catalog(table[["code", "name"]].itertuples(index=False, name=None))
    counts = {exchange: sum(s["symbol"].startswith(exchange) for s in stocks.values())
              for exchange in ("sh", "sz", "bj")}
    if counts["sh"] < 2000 or counts["sz"] < 2500 or counts["bj"] < 200:
        raise RuntimeError(f"交易所名单覆盖异常：{counts}")
    return stocks


def sync(now, list_stocks=exchange_roster, fetch=download):
    if now.hour < 16:
        print("当前早于北京时间 16:00，等待下次收盘后同步。", flush=True)
        return 0
    day = now.date().isoformat()
    with closing(connect()) as conn:
        run = conn.execute("SELECT universe,manifest,state FROM sync_runs WHERE day=?", (day,)).fetchone()
        if run is None:
            universe = json.dumps(list_stocks(), ensure_ascii=False, sort_keys=True)
            with conn:
                conn.execute("INSERT INTO sync_runs VALUES (?,?,?,?,?)",
                             (day, universe, manifest(universe, now), "running", datetime.now(CHINA).isoformat()))
        else:
            universe, frozen, state = run
            if state == "done":
                return 0
            if frozen != manifest(universe, now):
                raise RuntimeError("恢复时源码或环境与当日冻结清单不同。")
        stocks = json.loads(universe)
        complete = {row[0] for row in conn.execute("SELECT code FROM quotes WHERE day=? AND basis=?", (day, SOURCE))}
        pending = [stock for code, stock in stocks.items() if code not in complete]
        print(f"{day} roster={len(stocks)} resumed={len(complete)} pending={len(pending)}", flush=True)
        actual = fetch is download
        shared = review_rows(now) if actual else {}
        if actual:
            print(f"{day} latest review raw eligible={len(shared)}", flush=True)
        with conn:
            conn.execute("UPDATE sync_runs SET state=?,heartbeat=? WHERE day=?",
                         ("running", datetime.now(CHINA).isoformat(), day))
        limiter = Lock()
        next_start = 0.0

        def paced_fetch(stock, processes):
            nonlocal next_start
            with limiter:
                sleep(max(0, next_start - monotonic()))
                next_start = monotonic() + 0.25
            if actual:
                return processes.submit(fetch_for_review, stock["symbol"], now, shared.get(stock["code"])).result()
            return fetch(stock["symbol"], now)

        with (
            ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as processes,
            ThreadPoolExecutor(max_workers=6) as executor,
        ):
            jobs = {executor.submit(paced_fetch, stock, processes): stock["code"] for stock in pending}
            for done, future in enumerate(as_completed(tuple(jobs)), start=1):
                code = jobs.pop(future)
                with conn:
                    try:
                        basis, bars = future.result()
                    except (ValueError, OSError) as exc:
                        conn.execute("INSERT OR REPLACE INTO failed_quotes VALUES (?,?,?)", (day, code, str(exc)))
                    else:
                        conn.execute("INSERT OR REPLACE INTO quotes VALUES (?,?,?,?)",
                                     (code, day, basis, json.dumps(bars, separators=(",", ":"))))
                        conn.execute("DELETE FROM failed_quotes WHERE day=? AND code=?", (day, code))
                    conn.execute("UPDATE sync_runs SET heartbeat=? WHERE day=?", (datetime.now(CHINA).isoformat(), day))
                if done % 50 == 0:
                    print(f"{day} checked={done}/{len(pending)}", flush=True)
        count = conn.execute("SELECT count(*) FROM quotes WHERE day=? AND basis=?", (day, SOURCE)).fetchone()[0]
        failures = len(stocks) - count
        with conn:
            conn.execute("UPDATE sync_runs SET state=?,heartbeat=? WHERE day=?",
                         ("partial" if failures else "done", datetime.now(CHINA).isoformat(), day))
        print(f"{day} stored={count}/{len(stocks)} failed={failures}", flush=True)
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(sync(datetime.now(CHINA)))
