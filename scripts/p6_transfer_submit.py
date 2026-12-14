"""Publish the frozen P6 single-leg comparison on the SCNet login node."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess


ROOT = Path.cwd()
ARMS = {"T2": 43, "F432": 43, "SERIAL_ID": 45}


def save(dest, value):
    tmp = dest.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(dest)


def submit(phase):
    folder = ROOT / "submission"
    folder.mkdir(exist_ok=True)
    with (folder / "registry.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        def one(stage, arm, seed=0, deps=()):
            name = "-".join(["p6x", stage, arm, str(seed)])
            receipt = folder / (name + ".json")
            if receipt.exists():
                return json.loads(receipt.read_text())["id"]
            intent = receipt.with_suffix(".intent")
            if intent.exists():
                raise RuntimeError("reconcile existing submission intent " + name)
            gpu = stage in ("gate", "member")
            argv = ["sbatch", "--parsable", "-J", name, "-p", "hx1hdtest", "-N1",
                    "--ntasks-per-node=" + ("16" if gpu else "4"),
                    "--time=" + ("01:30:00" if stage == "member" else "00:50:00"),
                    "--output=slurm-%j.out", "--error=slurm-%j.err"]
            if gpu:
                argv += ["--gres=dcu:1", "--exclude=f11r1n06,f11r3n09"]
            if deps:
                argv += ["--dependency=afterok:" + ":".join(deps), "--kill-on-invalid-dep=yes"]
            argv += ["run.slurm", stage, arm, str(seed)]
            save(intent, argv)
            job = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True)
            if job.returncode:
                # Slurm explicitly rejected this request; it has no assigned job ID.
                if not job.stdout.strip() and "job submit limit" in job.stderr.lower() or (
                        not job.stdout.strip() and "QOSMaxSubmitJobPerUserLimit" in job.stderr):
                    intent.rename(intent.with_suffix(".limited-" + str(os.getpid())))
                    raise RuntimeError("queue full; rerun the same phase when capacity frees")
                raise RuntimeError(job.stderr.strip())
            jid = job.stdout.strip().split(";")[0]
            assert jid.isdigit(), job.stdout
            save(receipt, dict(id=jid, name=name, argv=argv))
            roster = {x["id"]: x["name"] for x in
                      (json.loads(p.read_text()) for p in folder.glob("p6x-*.json"))}
            save(folder / "jobs.json", roster)
            print(jid, name, flush=True)
            return jid

        assert ROOT == Path.home() / "quant-p6-transfer-20261212-a001"
        subprocess.run(["sha256sum", "--quiet", "-c", "train.sha256"], check=True)
        gates = {arm: one("gate", arm, start) for arm, start in ARMS.items()}
        if phase == "gate":
            return
        members = {}
        for arm, start in ARMS.items():
            members[arm] = [one("member", arm, seed, [gates[arm]]) for seed in range(start, 47)]
        if phase == "member":
            return
        subprocess.run(["sha256sum", "--quiet", "-c", "book.sha256"], check=True)
        replays = [one("book", arm, deps=ids) for arm, ids in members.items()]
        one("report", "ALL", deps=replays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("gate", "member", "book"))
    submit(p.parse_args().phase)
