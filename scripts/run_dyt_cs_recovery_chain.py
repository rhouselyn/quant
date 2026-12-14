"""Durable, headless recovery for the three queued DyT cross-section batches."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/dyt_cs_recovery_chain_v1"
STATE = OUT / "state.json"
LOCK = OUT / "worker.lock"
POLL_SECONDS = 30
BATCHES = (
    ("followup", ROOT / "scripts/resume_dyt_cs_followup_frozen.py",
     ROOT / "outputs/dyt_cs_followup_v1"),
    ("industry", ROOT / "scripts/resume_dyt_cs_industry_frozen.py",
     ROOT / "outputs/dyt_cs_industry_v1"),
    ("soft_industry", ROOT / "scripts/resume_dyt_cs_soft_industry_frozen.py",
     ROOT / "outputs/dyt_cs_soft_industry_v1"),
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def process_identity(pid):
    try:
        process = psutil.Process(int(pid))
        return {"pid": process.pid, "created": process.create_time()}
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
        return None


def same_process(identity):
    current = process_identity((identity or {}).get("pid"))
    return bool(current and abs(current["created"] - float(identity["created"])) < 1e-6)


def batch_complete(batch):
    state_path = batch / "state.json"
    marker_path = batch / "report/complete.json"
    if not state_path.is_file() or not marker_path.is_file():
        return False
    return read(state_path).get("status") == "complete" and read(marker_path).get("status") == "complete"


def set_state(status, **extra):
    write(STATE, {"status": status, "worker": process_identity(os.getpid()),
                  "updated_at": now(), **extra})


def acquire_lock():
    OUT.mkdir(parents=True, exist_ok=True)
    token = {"worker": process_identity(os.getpid()), "started_at": now()}
    try:
        handle = LOCK.open("x", encoding="utf8")
    except FileExistsError:
        old = read(LOCK)
        if same_process(old.get("worker")):
            raise RuntimeError(f"recovery worker already active: {old}")
        archive = OUT / f"worker.stale_{datetime.now():%Y%m%d_%H%M%S}.json"
        os.replace(LOCK, archive)
        handle = LOCK.open("x", encoding="utf8")
    json.dump(token, handle)
    handle.flush()
    return handle, token


def wait_for_recovered_child(record):
    identity = record.get("child")
    if not same_process(identity):
        return
    batch_name = record.get("batch")
    while same_process(identity):
        set_state("recovering_child", batch=batch_name, child=identity,
                  note="waiting for an already-running child before any restart")
        time.sleep(POLL_SECONDS)


def run_batch(name, script, batch):
    if batch_complete(batch):
        set_state("skipped_complete", batch=name)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / f"{name}.log"
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("a", encoding="utf8") as log:
        log.write(f"\n[{now()}] starting {name}\n")
        log.flush()
        process = subprocess.Popen(
            [sys.executable, "-u", str(script)], cwd=ROOT, env=environment,
            stdout=log, stderr=subprocess.STDOUT, shell=False,
            creationflags=creationflags,
        )
        child = process_identity(process.pid)
        while process.poll() is None:
            set_state("running", batch=name, child=child, log=str(log_path))
            time.sleep(POLL_SECONDS)
        code = process.returncode
        log.write(f"[{now()}] finished {name} exit={code}\n")
        log.flush()
    if code != 0:
        raise RuntimeError(f"{name} exited {code}; see {log_path}")
    if not batch_complete(batch):
        raise RuntimeError(f"{name} exited zero without complete state and marker")


def main():
    handle, token = acquire_lock()
    try:
        if STATE.exists():
            wait_for_recovered_child(read(STATE))
        for name, script, batch in BATCHES:
            run_batch(name, script, batch)
        set_state("complete", batches=[name for name, _, _ in BATCHES])
        return 0
    except Exception as error:
        set_state("failed", error=repr(error))
        return 1
    finally:
        handle.close()
        if LOCK.exists() and read(LOCK) == token:
            LOCK.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
