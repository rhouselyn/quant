"""Reboot-safe, headless recovery for the queued DyT cross-section batches."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/dyt_cs_recovery_chain_v1"
STATE = OUT / "state.json"
LOCK = OUT / "worker.lock"
POLL_SECONDS = 30
READ_RETRIES = 5
READ_RETRY_SECONDS = 0.2
BATCHES = (
    ("followup", ROOT / "scripts/resume_dyt_cs_followup_frozen.py",
     ROOT / "outputs/dyt_cs_followup_v1"),
    ("industry", ROOT / "scripts/resume_dyt_cs_industry_frozen.py",
     ROOT / "outputs/dyt_cs_industry_v1"),
    ("soft_industry", ROOT / "scripts/resume_dyt_cs_soft_industry_a2.py",
     ROOT / "outputs/dyt_cs_soft_industry_v1"),
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    path = Path(path)
    error = None
    for attempt in range(READ_RETRIES):
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except (OSError, json.JSONDecodeError) as current:
            error = current
            if attempt + 1 < READ_RETRIES:
                time.sleep(READ_RETRY_SECONDS)
    size = path.stat().st_size if path.exists() else None
    raise RuntimeError(f"unreadable JSON path={path} size={size}: {error!r}")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def archive(path, label):
    path = Path(path)
    folder = OUT / "recovery_archive"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = folder / f"{stamp}_{label}_{path.parent.name}_{path.name}"
    os.replace(path, target)
    return target


def process_identity(pid):
    try:
        process = psutil.Process(int(pid))
        return {"pid": process.pid, "created": process.create_time()}
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
        return None


def same_process(identity):
    current = process_identity((identity or {}).get("pid"))
    return bool(current and abs(current["created"] - float(identity["created"])) < 1e-6)


def matching_processes(text):
    needle = str(text).lower()
    matches = []
    for process in psutil.process_iter(["pid", "create_time", "cmdline"]):
        if process.pid == os.getpid():
            continue
        try:
            command = " ".join(process.info.get("cmdline") or []).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if needle in command:
            matches.append({"pid": process.pid, "created": process.info["create_time"]})
    return matches


def active_recovery_worker():
    matches = matching_processes(Path(__file__).name)
    return matches[0] if matches else None


def active_batch_processes(batch):
    return matching_processes(str(Path(batch).resolve()))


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
        try:
            old = read(LOCK)
        except RuntimeError:
            active = active_recovery_worker()
            if active:
                raise RuntimeError(f"corrupt worker lock with active recovery worker: {active}")
            archive(LOCK, "corrupt_worker_lock")
            handle = LOCK.open("x", encoding="utf8")
            old = None
        if old and same_process(old.get("worker")):
            raise RuntimeError(f"recovery worker already active: {old}")
        if old:
            archive(LOCK, "stale_worker_lock")
            handle = LOCK.open("x", encoding="utf8")
    json.dump(token, handle)
    handle.flush()
    os.fsync(handle.fileno())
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


def load_recovery_state():
    if not STATE.exists():
        return None
    try:
        return read(STATE)
    except RuntimeError:
        archived = archive(STATE, "corrupt_chain_state")
        return {"status": "corrupt_state_archived", "archive": str(archived)}


def wait_for_orphaned_batch_processes(name, batch):
    while True:
        active = active_batch_processes(batch)
        if not active:
            return
        set_state("recovering_batch_processes", batch=name, children=active,
                  note="waiting for surviving batch processes before lock recovery")
        time.sleep(POLL_SECONDS)


def archive_stale_batch_locks(batch):
    batch = Path(batch)
    for path in (batch / "supervisor.lock", ROOT / "outputs/dataset_v2/gpu.lock"):
        if not path.exists():
            continue
        try:
            owner = read(path)
        except RuntimeError:
            if path.name == "gpu.lock":
                raise RuntimeError(f"corrupt shared GPU lock requires inspection: {path}")
            archive(path, "corrupt_batch_lock")
            continue
        if owner.get("task") != batch.name:
            continue
        if process_identity(owner.get("pid")):
            raise RuntimeError(f"batch lock owner is still alive: {path}: {owner}")
        archive(path, "stale_batch_lock")


def run_batch(name, script, batch):
    if batch_complete(batch):
        set_state("skipped_complete", batch=name)
        return
    wait_for_orphaned_batch_processes(name, batch)
    archive_stale_batch_locks(batch)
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
    handle = None
    token = None
    try:
        handle, token = acquire_lock()
        record = load_recovery_state()
        if record:
            wait_for_recovered_child(record)
        for name, script, batch in BATCHES:
            run_batch(name, script, batch)
        set_state("complete", batches=[name for name, _, _ in BATCHES])
        return 0
    except Exception as error:
        set_state("failed", error=repr(error), traceback=traceback.format_exc())
        return 1
    finally:
        if handle is not None:
            handle.close()
        if token is not None and LOCK.exists():
            try:
                owned = read(LOCK) == token
            except RuntimeError:
                owned = False
            if owned:
                LOCK.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
