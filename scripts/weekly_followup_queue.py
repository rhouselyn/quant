"""Incremental GPU queue worker (followup runbook §1.2).

CPU processes write job requests to ``<root>/queue/inbox/<id>.json``; this
worker runs them strictly serially (one CUDA job at a time, enforced by an
exclusive ``queue/gpu.lock``), logging to ``logs/<id>.log`` and recording
state transitions atomically under ``queue/state/``.  Run from the repo root:

    python -u scripts/weekly_followup_queue.py --root outputs/weekly_followup_v1

Job JSON: {id, priority, needs:[gate files relative to root],
needs_states:[job ids], commands:[[argv...], ...], outputs:[files relative to
root], cfg_sha256?, data_sha256?}.  A job is ready when every needs file
exists and no needs_states job is failed/BLOCKED; it is done when all
commands exited 0 and every output exists.  Failed jobs keep their state —
fix and resubmit under a NEW attempt id.  Placing ``queue/closed`` drains the
queue: remaining jobs with unmet dependencies are marked BLOCKED and the
worker exits.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def atomic_write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    # Windows readers without FILE_SHARE_DELETE can briefly block replacement.
    delays = (.01, .02, .04, .08, .16, .32, .64, 1.)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def scan_jobs(root):
    """Inbox jobs sorted by (priority, id).  Half-written files are skipped:
    publishers must write a temp file and rename atomically."""
    jobs = []
    for path in sorted((Path(root) / "queue/inbox").glob("*.json")):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        job["_inbox_path"] = str(path)
        jobs.append(job)
    jobs.sort(key=lambda j: (int(j.get("priority", 100)), str(j.get("id"))))
    return jobs


def read_state(root, job_id):
    path = Path(root) / "queue/state" / f"{job_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def set_state(root, job, state, **extra):
    record = dict(id=job["id"], state=state, priority=job.get("priority", 100),
                  submitted_at=job.get("submitted_at", ""),
                  cfg_sha256=job.get("cfg_sha256", ""), data_sha256=job.get("data_sha256", ""),
                  worker_pid=os.getpid(), **extra)
    atomic_write_json(Path(root) / "queue/state" / f"{job['id']}.json", record)


def deps_ready(root, job):
    files_ready = all((Path(root) / need).exists() for need in job.get("needs", []))
    states_ready = all((read_state(root, other) or {}).get("state") == "done"
                       for other in job.get("needs_states", []))
    return files_ready and states_ready


def deps_failed(root, job):
    """A needs_states producer failed or was BLOCKED — this job can never run."""
    for other in job.get("needs_states", []):
        state = read_state(root, other)
        if state is not None and state.get("state") in ("failed", "BLOCKED"):
            return True
    return False


def validate_outputs(root, job):
    invalid = []
    for name in job.get("outputs", []):
        path = Path(root) / name
        if not path.is_file() or not path.stat().st_size:
            invalid.append(name)
        elif job.get("hash_manifest") and path.suffix == ".parquet":
            from pyarrow.parquet import read_metadata
            if not read_metadata(path).num_rows:
                invalid.append(name)
    return invalid


def verify_job(root, job):
    if not job.get("hash_manifest"):
        return
    manifest = json.loads((root / job["hash_manifest"]).read_text(encoding="utf-8"))
    if not manifest.get("files") or not Path(job["cwd"]).is_absolute():
        raise ValueError("verified job requires inputs and an absolute cwd")
    if manifest.get("python", sys.version) != sys.version or any(
        importlib.metadata.version(pkg) != version
        for pkg, version in manifest.get("versions", {}).items()
    ):
        raise ValueError("job runtime differs from the registered environment")
    for name, expected in manifest["files"].items():
        path = Path(name)
        if not path.is_absolute():
            raise ValueError(f"relative input in manifest: {name}")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"input hash differs: {name}")
    for name, expected in manifest.get("gates", {}).items():
        gate = json.loads((root / name).read_text(encoding="utf-8"))
        if gate.get("pass") is not True or any(gate.get(k) != v for k, v in expected.items()):
            raise ValueError(f"gate rejected job: {name}")


def run_commands(job, log_path, cwd=REPO):
    codes = []
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(f"job {job['id']} started {time.strftime('%F %T')}\n")
        handle.write(f"worker PID {os.getpid()}\n")
        handle.flush()
        for cmd in job["commands"]:
            proc = subprocess.Popen([str(c) for c in cmd], stdout=handle,
                                    stderr=subprocess.STDOUT, shell=False, cwd=str(cwd))
            code = proc.wait()
            handle.write(f"\n$ {' '.join(str(c) for c in cmd)}\n  exit={code}\n")
            handle.flush()
            codes.append(code)
            if code != 0:
                break
        handle.write(f"job finished {time.strftime('%F %T')} codes={codes}\n")
    return codes


def run_once(root, poll_sleep=5.0):
    """One scheduler pass.  Returns True when a job was started (caller keeps
    polling); False when idle.  Terminal on queue close with only blocked
    jobs left (returns False and the caller's loop checks the close flag)."""
    root = Path(root)
    pending = []
    for job in scan_jobs(root):
        state = read_state(root, job["id"])
        if state is None:
            pending.append(job)
        elif state.get("state") == "done":
            continue          # completed jobs never re-run
        elif state.get("state") in ("failed", "BLOCKED"):
            continue          # terminal; resubmit under a new attempt id
        else:                 # stale 'running' from a dead worker: recoverable
            pending.append(job)
    for job in list(pending):
        if deps_failed(root, job):
            set_state(root, job, "BLOCKED", reason="dependency failed")
            pending.remove(job)
    ready = [j for j in pending if deps_ready(root, j)]
    if ready:
        job = ready[0]
        started = time.strftime("%F %T")
        set_state(root, job, "running", started_at=started,
                  commands=[list(map(str, c)) for c in job["commands"]])
        try:
            verify_job(root, job)
            codes = run_commands(job, root / "logs" / f"{job['id']}.log",
                                 cwd=job.get("cwd", REPO))
            missing = validate_outputs(root, job)
        except Exception as exc:
            set_state(root, job, "failed", finished_at=time.strftime("%F %T"),
                      reason=str(exc))
            return True
        ok = len(codes) == len(job["commands"]) and all(c == 0 for c in codes) and not missing
        set_state(root, job, "done" if ok else "failed", finished_at=time.strftime("%F %T"),
                  exit_codes=codes, missing_outputs=missing)
        return True
    if (root / "queue/closed").exists():
        for job in pending:
            set_state(root, job, "BLOCKED", reason="queue closed with unmet dependencies")
        return False
    atomic_write_json(root / "queue/state/heartbeat.json",
                      dict(pid=os.getpid(), at=time.strftime("%F %T")))
    time.sleep(poll_sleep)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu-lock", type=Path, help="shared lock for batches on the same GPU")
    args = parser.parse_args(argv)
    root = args.root
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "queue/state").mkdir(parents=True, exist_ok=True)
    lock_path = args.gpu_lock or root / "queue/gpu.lock"
    try:
        lock = lock_path.open("x")     # exclusive create; frees on worker exit
    except FileExistsError:
        try:
            stale = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception:
            stale = {"raw": lock_path.read_text(encoding="utf-8")[:120]}
        sys.exit(f"GPU lock exists ({stale}); confirm the old worker/CUDA processes "
                 f"are gone, then delete {lock_path}")
    lock.write(json.dumps(dict(pid=os.getpid(), started=time.strftime("%F %T"))))
    lock.flush()
    print(f"worker {os.getpid()} holds {lock_path}", flush=True)
    try:
        while True:
            if not run_once(root):
                if (root / "queue/closed").exists():
                    print("queue closed; worker exiting", flush=True)
                    break
    finally:
        lock.close()
        lock_path.unlink(missing_ok=True)
        print("worker released GPU lock", flush=True)


if __name__ == "__main__":
    main()
