"""Collect and verify the three single-leg experiments, then publish both reports."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


BATCH = "quant-p6-transfer-20261212-a001"
GATES = {"T2": 43, "F432": 43, "SERIAL_ID": 45}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def save(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2), encoding="utf8")
    temp.replace(path)


def returned_files(root):
    paths = []
    for arm, start in GATES.items():
        folder = root / "book_results" / arm
        receipt = read(folder / "complete.json")
        for name, digest in receipt["files"].items():
            assert sha(folder / name) == digest, (arm, name)
            paths.append(folder / name)
        paths.extend((folder / "complete.json", root / "receipts" / ("gate-" + arm + ".json")))
        for seed in range(start, 47):
            member = root / "members" / (arm + "-" + str(seed))
            info = read(member / "complete.json")
            assert (info["arm"], info["seed"]) == (arm, seed)
            for name, digest in info["files"].items():
                assert sha(member / name) == digest, (arm, seed, name)
                if name in ("weekly.parquet", "validation.json", "history.json", "selection/lock.json") or name.endswith(
                        ("resources.json", "training_metrics.csv", "config.yaml", "preprocessing.json")):
                    paths.append(member / name)
            paths.append(member / "complete.json")
    summary = root / "book_results" / "complete.json"
    report = read(summary)
    assert report["rows"] == 48
    for arm, digest in report["arms"].items():
        assert sha(root / "book_results" / arm / "complete.json") == digest
    paired = root / "book_results" / "paired.csv"
    assert sha(paired) == report["files"]["paired.csv"]
    return paths + [summary, paired, root / "submission" / "jobs.json"]


def package(root):
    import fcntl
    assert root == Path.home() / BATCH
    jobs = read(root / "submission/jobs.json")
    expected = {"p6x-report-ALL-0"}
    for arm, start in GATES.items():
        expected.update(["p6x-gate-%s-%d" % (arm, start), "p6x-book-%s-0" % arm])
        expected.update("p6x-member-%s-%d" % (arm, s) for s in range(start, 47))
    assert expected <= set(jobs.values())
    lines = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs),
             "-o", "JobIDRaw,JobName%52,State%32,ExitCode,NodeList%72,Elapsed,End"], universal_newlines=True)
    accounting = {x[0]: x[1:] for x in (line.strip().split("|") for line in lines.splitlines()) if x}
    for jid, name in jobs.items():
        assert accounting[jid][:3] == [name, "COMPLETED", "0:0"], (jid, accounting.get(jid))
        assert (root / "status" / (jid + ".exit")).read_text().strip() == "0"
        with (root / "status" / (name + ".lock")).open("r") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = returned_files(root)
    for jid in jobs:
        paths.extend([root / ("slurm-" + jid + ".out"), root / ("slurm-" + jid + ".err"),
                      root / "status" / (jid + ".exit")])
    paths.extend(sorted((root / "submission").glob("p6x-*.json")))
    receipt = root / "accepted.json"
    save(receipt, dict(jobs=accounting, files={p.relative_to(root).as_posix(): sha(p) for p in paths}))
    tmp = root / "return.tgz.partial"
    with tarfile.open(tmp, "w:gz") as archive:
        for path in [*paths, receipt]:
            archive.add(path, path.relative_to(root).as_posix(), recursive=False)
    tmp.replace(root / "return.tgz")
    save(root / "return.json", dict(sha256=sha(root / "return.tgz"), receipt=sha(receipt)))


def collect(project, root):
    if (root / "delivery.json").is_file():
        return
    scripts = project / "scripts"
    ssh = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
           "-o", "HostKeyAlias=[zzeshell.scnet.cn]:65032", "-o", "HostName=42.228.13.142"]
    remote = "scnet-bw"
    return_dir = root / "returned"
    if not return_dir.exists():
        ok = subprocess.run(["ssh", *ssh, remote, "cd ~/" + BATCH +
                             " && test -f book_results/complete.json && test -f submission/p6x-report-ALL-0.json"],
                            timeout=60)
        if ok.returncode == 1:
            print("awaiting SCNet report")
            return
        ok.check_returncode()
        command = ("cd ~/" + BATCH + " && if test ! -f return.json; then "
                   "flock -w 5 return.lock python3 collect_p6_transfer.py --package; fi")
        subprocess.run(["ssh", *ssh, remote, command], timeout=900, check=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            folder = Path(temp)
            for name in ("return.json", "return.tgz"):
                subprocess.run(["scp", *ssh, remote + ":" + BATCH + "/" + name, str(folder / name)],
                               timeout=900, check=True)
            manifest = read(folder / "return.json")
            assert sha(folder / "return.tgz") == manifest["sha256"]
            with tarfile.open(folder / "return.tgz") as archive:
                for obj in archive:
                    path = (folder / obj.name).resolve()
                    assert folder in path.parents and obj.isfile()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(obj) as inp, path.open("wb") as out:
                        import shutil
                        shutil.copyfileobj(inp, out)
            assert sha(folder / "accepted.json") == manifest["receipt"]
            for path, digest in read(folder / "accepted.json")["files"].items():
                assert sha(folder / path) == digest, path
            folder.rename(return_dir)
    import shutil
    for folder in (return_dir / "book_results").iterdir():
        dest = root / "book_results" / folder.name
        if folder.is_dir():
            shutil.copytree(folder, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(folder, dest)
    for name in ("report_p6_transfer_members.py", "report_p6_transfer_portfolio.py", "report_p6_all_history.py"):
        assert sha(scripts / name) == read(root / "delivery-inputs.json")[name], name
    subprocess.run([sys.executable, "-B", str(scripts / "report_p6_transfer_members.py"),
                    "--members", str(return_dir / "members")], cwd=project, check=True)
    subprocess.run([sys.executable, "-B", str(scripts / "report_p6_transfer_portfolio.py"),
                    "--root", str(root)], cwd=project, check=True)
    report = root / "report" / "结果.md"
    save(root / "delivery.json", dict(report=sha(report), member_report=sha(root / "member_report/complete.json"),
         portfolio=sha(root / "book_results/complete.json"), source_receipt=sha(return_dir / "accepted.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package", action="store_true")
    cli.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    if args.package:
        package(Path.cwd())
    else:
        project = args.project.resolve()
        collect(project, project / "outputs/p6_transfer_v1/a001")
