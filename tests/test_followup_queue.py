"""Queue worker self-tests (followup runbook §1.2).

Uses fake jobs whose commands are plain python -c snippets writing marker
files, so no GPU is touched.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import weekly_followup_queue as q


def write_job(root, job_id, priority=10, needs=(), needs_states=(),
              commands=(), outputs=()):
    payload = dict(id=job_id, priority=priority, needs=list(needs),
                   needs_states=list(needs_states),
                   commands=[list(c) for c in commands], outputs=list(outputs))
    tmp = root / "queue/inbox" / f"{job_id}.json.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    target = root / "queue/inbox" / f"{job_id}.json"
    target.unlink(missing_ok=True)   # Windows rename does not overwrite
    tmp.rename(target)


def ok_cmd(target, text="ok"):
    return [sys.executable, "-c",
            f"import pathlib; pathlib.Path(r'{target}').write_text('{text}')"]


def fail_cmd():
    return [sys.executable, "-c", "import sys; sys.exit(3)"]


class QueueWorkerTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name) / "batch"
        (self.root / "queue/inbox").mkdir(parents=True)
        (self.root / "queue/state").mkdir(parents=True)
        (self.root / "logs").mkdir(parents=True)
        (self.root / "runs").mkdir(parents=True)

    def tearDown(self):
        self._td.cleanup()

    def drain(self, max_passes=50):
        for _ in range(max_passes):
            if not q.run_once(self.root, poll_sleep=0):
                break

    def test_two_ok_one_failed_unrelated_still_runs(self):
        write_job(self.root, "fail_a1", priority=10, commands=[fail_cmd()])
        write_job(self.root, "ok1_a1", priority=20,
                  commands=[ok_cmd(self.root / "runs/ok1.marker")],
                  outputs=["runs/ok1.marker"])
        write_job(self.root, "ok2_a1", priority=30,
                  commands=[ok_cmd(self.root / "runs/ok2.marker")],
                  outputs=["runs/ok2.marker"])
        self.drain()
        states = {i: q.read_state(self.root, i)["state"]
                  for i in ("fail_a1", "ok1_a1", "ok2_a1")}
        self.assertEqual(states, {"fail_a1": "failed", "ok1_a1": "done", "ok2_a1": "done"})
        self.assertEqual(q.read_state(self.root, "fail_a1")["exit_codes"], [3])

    def test_done_jobs_never_rerun(self):
        marker = self.root / "runs/ok.marker"
        write_job(self.root, "ok_a1", commands=[ok_cmd(marker)], outputs=["runs/ok.marker"])
        self.drain()
        self.assertTrue(marker.exists())
        marker.unlink()
        # re-deliver the same id: state is done, so it must not re-run
        write_job(self.root, "ok_a1", commands=[ok_cmd(marker)], outputs=["runs/ok.marker"])
        q.run_once(self.root, poll_sleep=0)
        self.assertFalse(marker.exists())

    def test_failed_dependency_blocks_and_close_drains(self):
        write_job(self.root, "producer_a1", priority=10,
                  commands=[fail_cmd()], outputs=["runs/never.marker"])
        write_job(self.root, "consumer_a1", priority=20, needs_states=["producer_a1"],
                  commands=[ok_cmd(self.root / "runs/c.marker")])
        write_job(self.root, "waiting_a1", priority=30, needs=["registry/never.ok"],
                  commands=[ok_cmd(self.root / "runs/w.marker")])
        self.drain()
        self.assertEqual(q.read_state(self.root, "producer_a1")["state"], "failed")
        self.assertEqual(q.read_state(self.root, "consumer_a1")["state"], "BLOCKED")
        # waiting_a1 keeps waiting until the queue closes
        self.assertIsNone(q.read_state(self.root, "waiting_a1"))
        (self.root / "queue/closed").write_text("", encoding="utf-8")
        self.drain()
        self.assertEqual(q.read_state(self.root, "waiting_a1")["state"], "BLOCKED")

    def test_priority_order_and_gate_files(self):
        first = self.root / "runs/first.marker"
        write_job(self.root, "low_a1", priority=90,
                  commands=[ok_cmd(self.root / "runs/low.marker")])
        write_job(self.root, "high_a1", priority=5, needs=["registry/gate.ok"],
                  commands=[ok_cmd(self.root / "runs/high.marker")])
        # gate missing: the low-priority job runs first
        q.run_once(self.root, poll_sleep=0)
        self.assertEqual(q.read_state(self.root, "low_a1")["state"], "done")
        (self.root / "registry").mkdir(exist_ok=True)
        (self.root / "registry/gate.ok").write_text("", encoding="utf-8")
        self.drain()
        self.assertEqual(q.read_state(self.root, "high_a1")["state"], "done")

    def test_missing_output_marks_failed(self):
        write_job(self.root, "liar_a1", commands=[ok_cmd(self.root / "runs/other.marker")],
                  outputs=["runs/promised.marker"])
        self.drain()
        state = q.read_state(self.root, "liar_a1")
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["missing_outputs"], ["runs/promised.marker"])

    def test_gpu_lock_is_exclusive(self):
        lock = self.root / "queue/gpu.lock"
        handle = lock.open("x")
        try:
            with self.assertRaises(SystemExit):
                q.main(["--root", str(self.root)])
        finally:
            handle.close()
            lock.unlink()


if __name__ == "__main__":
    unittest.main()
