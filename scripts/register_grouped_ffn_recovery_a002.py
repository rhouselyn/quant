"""Recover grouped-FFN jobs from an unrelated failed sequencing marker.

The a001 GPU jobs never started.  Their only blocker is an external
``order_after_paths`` marker from the DyT/industry queue, which is resource
ordering rather than a data dependency.  This script preserves those jobs and
their states, publishes new a002 IDs against the same frozen inputs, and marks
only the dormant a001 consumers as superseded/BLOCKED.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKER_ROOT = ROOT / "outputs" / "research_worker_v1"
WORKER_FILE = WORKER_ROOT / "host_a001" / "durable_research_worker.py"
RECOVERY_ROOT = ROOT / "outputs" / "grouped_ffn_queue_recovery_a002"
ACTIVE = RECOVERY_ROOT / "active_attempt.json"

ID_MAP = {
    "grouped_ffn_a001_industry": "grouped_ffn_a002_industry",
    "grouped_ffn_a001_gmm": "grouped_ffn_a002_gmm",
    "grouped_ffn_a001_report": "grouped_ffn_a002_report",
    "grouped_ffn_ap_a001_train": "grouped_ffn_ap_a002_train",
    "grouped_ffn_ap_a001_report": "grouped_ffn_ap_a002_report",
}
PREFLIGHTS = ("grouped_ffn_a001_preflight", "grouped_ffn_ap_a001_preflight")


def load_worker():
    sys.path.insert(0, str(WORKER_FILE.parent))
    spec = importlib.util.spec_from_file_location("grouped_ffn_durable_worker", WORKER_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load durable worker: {WORKER_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_job(job: dict) -> dict:
    return {key: value for key, value in job.items() if not key.startswith("_")}


def build_jobs(worker) -> list[dict]:
    existing = {job["id"]: job for job in worker.original.scan_jobs(WORKER_ROOT)}
    missing = sorted(set(ID_MAP) - set(existing))
    if missing:
        raise AssertionError(f"missing frozen a001 jobs: {missing}")

    jobs = []
    for old_id, new_id in ID_MAP.items():
        job = clean_job(existing[old_id])
        job["id"] = new_id
        job["attempt"] = "grouped-ffn-ap-a002" if "_ap_" in new_id else "grouped-ffn-a002"
        job["needs_states"] = [ID_MAP.get(dep, dep) for dep in job.get("needs_states", [])]
        job["order_after"] = [ID_MAP.get(dep, dep) for dep in job.get("order_after", [])]
        job["order_after_paths"] = []
        job["supersedes"] = old_id
        job["recovery_reason"] = "unrelated DyT sequencing marker failed after grouped inputs froze"
        jobs.append(job)
    return jobs


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def state(worker, job_id: str) -> dict:
    return worker.original.read_state(WORKER_ROOT, job_id) or {}


def dormant_or_false_running(worker, job: dict, job_state: dict) -> bool:
    if job_state.get("state") in (None, "BLOCKED"):
        return True
    if job_state.get("state") != "running" or job_state.get("child"):
        return False
    # verify_job() refreshes a job heartbeat while hashing large manifests.
    # A diagnostic invocation can therefore leave a false running state even
    # though run_job() was never reached.  Accept that state only when its
    # recorder is dead and no command payload/receipt exists at all.
    if worker.identity_alive(job_state.get("worker")) is not False:
        return False
    for index in range(len(job["commands"])):
        if any(path.exists() for path in worker.command_paths(WORKER_ROOT, job, index)):
            return False
    return True


def check(worker) -> dict:
    active = read_json(ACTIVE)
    if not active:
        raise AssertionError(f"active a002 pointer missing: {ACTIVE}")
    jobs = build_jobs(worker)
    by_id = {job["id"]: job for job in worker.original.scan_jobs(WORKER_ROOT)}

    for preflight in PREFLIGHTS:
        if state(worker, preflight).get("state") != "done":
            raise AssertionError(f"preflight not done: {preflight}")
    for old_id, new_id in ID_MAP.items():
        old_state = state(worker, old_id)
        if old_state.get("state") != "BLOCKED" or old_state.get("superseded_by") != new_id:
            raise AssertionError(f"old job not preserved as superseded: {old_id}")
        if new_id not in by_id:
            raise AssertionError(f"new job missing: {new_id}")
        expected = next(job for job in jobs if job["id"] == new_id)
        if worker.digest(by_id[new_id]) != worker.digest(expected):
            raise AssertionError(f"new job changed after publication: {new_id}")
        if active["job_digests"].get(new_id) != worker.digest(expected):
            raise AssertionError(f"active pointer digest mismatch: {new_id}")

    industry = by_id[ID_MAP["grouped_ffn_a001_industry"]]
    if industry.get("order_after_paths"):
        raise AssertionError("a002 industry job still has the unrelated sequencing marker")
    worker.validate_jobs(list(by_id.values()))
    return {
        "pass": True,
        "active_attempt": active["attempt"],
        "jobs": list(active["job_digests"]),
        "first_job_state": state(worker, industry["id"]).get("state", "NO_STATE"),
    }


def register(worker) -> dict:
    if ACTIVE.exists():
        return check(worker)
    jobs = build_jobs(worker)
    existing = {job["id"]: job for job in worker.original.scan_jobs(WORKER_ROOT)}
    for preflight in PREFLIGHTS:
        if state(worker, preflight).get("state") != "done":
            raise AssertionError(f"preflight not done: {preflight}")
    for old_id in ID_MAP:
        old_state = state(worker, old_id)
        if not dormant_or_false_running(worker, existing[old_id], old_state):
            raise AssertionError(f"refusing to supersede started/terminal job: {old_id}={old_state}")

    # The old jobs are not ready because their sequencing marker is absent, so
    # preserving them as BLOCKED before publication cannot interrupt a command.
    for old_id, new_id in ID_MAP.items():
        worker.set_state(
            WORKER_ROOT,
            existing[old_id],
            "BLOCKED",
            reason="superseded before command start; external sequencing marker failed",
            superseded_by=new_id,
        )
    for job in jobs:
        worker.publish_job(WORKER_ROOT, job)

    record = {
        "status": "registered",
        "attempt": "grouped-ffn-a002",
        "created_at": datetime.now().astimezone().isoformat(),
        "reason": "a001 was dormant behind an unrelated failed DyT ordering marker",
        "preflights_reused": list(PREFLIGHTS),
        "superseded": ID_MAP,
        "job_digests": {job["id"]: worker.digest(job) for job in jobs},
    }
    worker.write(ACTIVE, record)
    return check(worker)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "register"))
    args = parser.parse_args()
    worker = load_worker()
    result = check(worker) if args.mode == "check" else register(worker)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
