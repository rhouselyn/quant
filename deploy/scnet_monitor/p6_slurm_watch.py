"""Record scheduler release of the named P6 jobs from the SCNet job detail UI."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time

from monitor import Controller, atomic_json


DETAIL = "https://www.scnet.cn/ui/console/index.html#/job-detail/current?clusterId=20091&user=houselyn&jobId="
TERMINAL = {"完成", "已完成", "失败", "已失败", "取消", "已取消", "超时", "运行超时", "已终止",
            "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED"}
STAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
FIELDS = """(() => {
  const header = document.querySelector('.job-detail-top__title');
  if (!header) return null;
  const text = selector => header.querySelector(selector)?.innerText.trim() || '';
  const id = text('.title-jobId').match(/\d+/)?.[0];
  if (!id) return null;
  const details = Object.fromEntries([...document.querySelectorAll('.content-item')].map(el => [
    el.querySelector('.content-item-label')?.textContent.trim(),
    el.querySelector('.content-item-value')?.textContent.trim()]));
  return {id, name: text('.title-jobName:not(.flex-shrink-0)'),
    status: text('.job-status-text'), ended_at: details['结束时间'] || ''};
})()"""


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobConsole(Controller):
    def __init__(self, home, batch):
        super().__init__(home)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", batch):
            raise ValueError("invalid batch directory")
        self.batch = batch

    def browser(self, *args):
        command = [self.cfg["agent_browser"], "--session", "p6-slurm-" + self.batch,
                   "--executable-path", self.cfg["chrome"], "--profile",
                   str(self.home / "slurm-watch" / self.batch / "profile"), *args]
        result = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=65)
        if result.returncode:
            raise RuntimeError("browser operation failed: " + args[0])
        return result.stdout.strip()

    def observation(self, job_id, name):
        url = DETAIL + job_id
        self.open(url)
        def probe():
            if self.browser("get", "url").startswith("https://www.scnet.cn/sso/login"):
                if self.auth_attempted:
                    return None
                self.auth_attempted = True
                self.browser("auth", "login", "scnet", "--no-navigate")
                self.url = None
                self.open(url)
                return None
            fields = self.js(FIELDS)
            if not fields or fields.get("id") != job_id or fields.get("name") != name or not fields.get("status"):
                return None
            return fields
        fields = self.until(probe, 60)
        self.auth_attempted = False
        ended = fields["status"] in TERMINAL and STAMP.fullmatch(fields["ended_at"]) is not None
        return {**fields, "seen_at_utc": utc(), "released": ended,
                "release_evidence": "terminal_state_and_end_time" if ended else ""}


def roster(path):
    jobs = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError("an explicitly registered job roster is required")
    for job_id, name in jobs.items():
        if not re.fullmatch(r"[1-9][0-9]{0,17}", job_id) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", name):
            raise ValueError("invalid job identity")
    return jobs


def poll(controller, jobs, state, dest):
    if not set(state["jobs"]).issubset(jobs):
        raise ValueError("a registered job was removed")
    for job_id, name in jobs.items():
        old = state["jobs"].get(job_id, {})
        if old and old["name"] != name:
            raise ValueError("registered job name has changed")
        if old.get("released"):
            continue
        try:
            row = controller.observation(job_id, name)
            # The official detail page omits the end-time field for some FAILED jobs.
            # Keep that field empty and corroborate a terminal state across fresh polls.
            if (not row["released"] and row["status"] in TERMINAL
                    and old.get("status") == row["status"] and old.get("seen_at_utc") != row["seen_at_utc"]):
                row.update(released=True, release_evidence="terminal_state_observed_twice")
        except (TimeoutError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            row = {**old, "name": name, "error": type(exc).__name__, "attempted_at_utc": utc()}
        state["jobs"][job_id] = row
        state["checked_at_utc"] = utc()
        state["all_released"] = all(state["jobs"].get(k, {}).get("released", False) for k in jobs)
        atomic_json(dest, state)
    return state.get("all_released", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    home = Path(__file__).resolve().parent
    controller = JobConsole(home, args.directory.name)
    dest = args.directory / "state.json"
    state = json.loads(dest.read_text(encoding="utf8")) if dest.exists() else {"jobs": {}}
    while True:
        try:
            done = poll(controller, roster(args.directory / "jobs.json"), state, dest)
        finally:
            controller.browser("close")
            controller.url = None
        if done or args.once:
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
