"""Recover the soft-industry experiment in the existing persistent worker."""
import importlib.metadata
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OLD = ROOT / "outputs/dyt_cs_soft_industry_v1"
PARENT = ROOT / "outputs/dyt_cs_industry_v1"
OUT = OLD / "attempts/a005"
SOURCE = OUT / "source"
WORKER = ROOT / "outputs/research_worker_v1"
PREFIX = "soft_industry_a005_"


def bind():
    import run_dyt_cs_soft_industry as w

    w.OUT = OUT
    w.SOURCE = SOURCE
    w.bind()
    return w


def preflight(w, device):
    import check_dyt_cs_soft_industry as check

    if device == "cpu":
        # Keep the exact comparison and every operation, changing only the device.
        check.CODE = check.CODE.replace(".cuda()", "").replace("device='cuda'", "device='cpu'")
        for arm in w.CONTROL_ARMS:
            check.bridge(arm)
        w.q.write(OUT / "cpu_bridge.json", {"status": "pass", "device": "cpu",
                  "arms": list(w.CONTROL_ARMS)})
        return
    assert w.q.read(OUT / "cpu_bridge.json")["status"] == "pass"
    # The CPU job owns the bridge. The original training-device checks still run.
    check.bridge = lambda *_: None
    check.main()
    receipt = w.q.read(OUT / "preflight.json")
    receipt["bridge_sha"] = w.q.sha(OUT / "cpu_bridge.json")
    w.q.write(OUT / "preflight.json", receipt)


def score(q, stage, target, spec):
    validation = stage == "validation"
    path = Path(spec["validation_scores" if validation else "test_scores"])
    meta = path.with_suffix(".json")
    if path.is_file() and meta.is_file():
        assert q.read(meta)["scores_sha256"] == q.sha(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("partial_" + path.name)
    partial.unlink(missing_ok=True)
    partial.with_suffix(".json").unlink(missing_ok=True)
    q.command("score_dataset_standard.py", "validation" if validation else "test", "--run", target,
              "--snapshot", q.STANDARD / ("validation" if validation else "history"), "--out", partial,
              "--device", "cuda", *([] if validation else ["--lock", spec["lock"]]))
    assert q.read(partial.with_suffix(".json"))["scores_sha256"] == q.sha(partial)
    partial.replace(path)
    partial.with_suffix(".json").replace(meta)


def run(stage, key=None):
    import torch

    w = bind()
    q = w.q
    if stage in ("cpu", "cuda"):
        preflight(w, stage)
        return

    plan = q.read(OUT / "experiment.json")
    if stage == "lock":
        specs = plan["controls"] + [entry["spec"] for entry in plan["members"].values()]
        for spec in specs:
            q.verify_scores(spec, "validation")
        q.immutable(OUT / "validation_locks.json",
                    {key: q.sha(item["spec"]["lock"]) for key, item in plan["members"].items()})
        q.immutable(OUT / "specs.json", specs)
        return
    if stage == "report":
        from threadpoolctl import threadpool_limits
        import report_dyt_cs_soft_industry as report

        with threadpool_limits(limits=4):
            report.main()
        marker = q.read(OUT / "report/complete.json")
        assert marker["status"] == "complete" and marker["members"] == 12
        for name, digest in marker["artifacts"].items():
            assert q.sha(name) == digest, name
        return

    item = plan["members"][key]
    spec = item["spec"]
    target = Path(spec["run"])
    state = target / "training_state.pt"
    if stage == "train":
        saved = torch.load(state, map_location="cpu", weights_only=True) if state.exists() else None
        if saved is None or saved["completed_epochs"] < 8 or not (target / "resources.json").is_file():
            q.command("run_weekly_architecture.py", "train", "--root", OUT, "--dev-data", q.TRAIN,
                      "--cfg", item["config"], "--run", target, "--device", "cuda",
                      *(["--resume"] if saved else []))
        assert torch.load(state, map_location="cpu", weights_only=True)["completed_epochs"] == 8
        assert all((target / f"epoch_{i}.pt").is_file() for i in range(1, 9))
    elif stage == "validation":
        score(q, stage, target, spec)
    elif stage == "select":
        if not Path(spec["lock"]).is_file():
            q.command("evaluate_dataset_three_year.py", "select", "--run", target,
                      "--scores", spec["validation_scores"], "--snapshot", q.STANDARD / "validation",
                      "--out", Path(spec["lock"]).parent, "--tape", q.TAPE,
                      "--eligibility", q.TAPE.with_name("eligibility.parquet"))
        q.verify_scores(spec, "validation")
    elif stage == "history":
        assert q.read(OUT / "validation_locks.json")[key] == q.sha(spec["lock"])
        q.verify_scores(spec, "validation")
        score(q, stage, target, spec)
        q.verify_scores(spec, "test")
    else:
        raise ValueError(stage)


def prepare(worker):
    assert worker.read(PARENT / "state.json")["status"] == "complete"
    assert worker.read(PARENT / "report/complete.json")["status"] == "complete"
    original = worker.read(OLD / "input_manifest.json")
    controls = worker.read(OLD / "control_manifest.json")
    verify = {**original["files"], **controls["files"]}

    def sha(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    for path, digest in verify.items():
        assert sha(path) == digest, path
    shutil.copytree(OLD / "frozen_source", SOURCE, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    scripts = SOURCE / "scripts"
    for name in ("run_dyt_cs_soft_industry.py", "run_dyt_cs_followup.py", "run_p4_muon_seeds.py",
                 "check_dyt_cs_soft_industry.py", "report_dyt_cs_soft_industry.py",
                 "report_p4_muon_seeds.py"):
        code = (ROOT / "scripts" / name).read_text(encoding="utf8")
        code = code.replace("Path(__file__).resolve().parents[1]", repr(str(ROOT)))
        if name in ("run_p4_muon_seeds.py", "report_p4_muon_seeds.py", "report_dyt_cs_soft_industry.py"):
            code = code.replace("ROOT = " + repr(str(ROOT)), "ROOT = Path(" + repr(str(ROOT)) + ")")
        if name == "report_p4_muon_seeds.py":
            code = code.replace("ROOT / 'outputs/optimizer_activation_v1/frozen_source'", "Path(__file__).resolve().parents[1]")
        if name == "report_dyt_cs_soft_industry.py":
            code = code.replace("ROOT/'docs/research_20261201_soft_industry_pool_results.md'", "report/'results.md'")
        if name == "check_dyt_cs_soft_industry.py":
            code = code.replace("G0/G1 mean pools exact", "G0/G1 CPU mean pools exact")
            code = code.replace("check=True, cwd=w.ROOT)", "check=True, cwd=w.ROOT, creationflags=subprocess.CREATE_NO_WINDOW)")
        if name == "run_p4_muon_seeds.py":
            code = code.replace("env=environ, check=True)", "env=environ, check=True, creationflags=subprocess.CREATE_NO_WINDOW)")
        (scripts / name).write_text(code, encoding="utf8")
    shutil.copy2(Path(__file__), scripts)
    shutil.copy2(OLD / "base_dev.yaml", OUT)
    shutil.copytree(OLD / "configs", OUT / "configs", dirs_exist_ok=True)
    for name in ("control_manifest.json", "control_specs.json", "rule_lock.json"):
        shutil.copy2(OLD / name, OUT)
    policy = ROOT / "docs/research_20261203_soft_industry_recovery.md"
    shutil.copy2(policy, SOURCE)
    members = {}
    for item in original["configs"]:
        arm, seed = item["arm"], item["seed"]
        key = f"{arm}_s{seed}"
        members[key] = dict(config=str(OUT / "configs" / Path(item["config"]).name),
                            spec=dict(arm=arm, seed=seed, run=str(OUT / "runs" / f"research_{arm}_F0_s{seed}_a1"),
                                      validation_scores=str(OUT / "scores" / key / "validation.parquet"),
                                      test_scores=str(OUT / "scores" / key / "test.parquet"),
                                      lock=str(OUT / "selections" / key / "lock.json")))
    worker.write(OUT / "experiment.json", dict(members=members, controls=worker.read(OLD / "control_specs.json")))
    files = {str(p): sha(p) for p in [*(p for p in SOURCE.rglob("*") if p.is_file()),
             *(OUT / "configs").glob("*.yaml"), *(OUT / n for n in ("base_dev.yaml", "experiment.json",
             "control_manifest.json", "control_specs.json", "rule_lock.json"))]}
    files.update({name: digest for name, digest in verify.items()
                  if not Path(name).is_relative_to(OLD) and Path(name).suffix not in (".md", ".py")})
    files.update({str(p): sha(p) for p in (PARENT / "frozen_source/src").rglob("*.py")})
    manifest = OUT / "input_manifest.json"
    worker.write(manifest, dict(python=sys.version, files=files, versions={
        name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "PyYAML", "pyarrow")}))
    pythonpath = os.pathsep.join(map(str, (scripts, SOURCE / "src")))
    jobs = []

    def job(stage, ids, outputs, key=None, resource="cpu"):
        id = PREFIX + stage + ("_" + key.lower() if key else "")
        jobs.append(dict(id=id, attempt="soft-industry-a005", priority=65, resource=resource,
                         cwd=str(SOURCE), hash_manifest=str(manifest), resume_safe=True,
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONPATH=pythonpath, PYTHONDONTWRITEBYTECODE="1",
                                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", USE_TF="0", USE_FLAX="0"),
                         needs_states=ids, outputs=[str(p) for p in outputs],
                         commands=[[sys.executable, "-B", "-u", str(scripts / Path(__file__).name),
                                    stage, *([key] if key else [])]]))
        return id

    cpu = job("cpu", [], [OUT / "cpu_bridge.json"])
    cuda = job("cuda", [cpu], [OUT / "preflight.json"], resource="gpu")
    selection = []
    for key, item in members.items():
        spec = item["spec"]
        run_dir = Path(spec["run"])
        train = job("train", [cuda], [run_dir / "training_state.pt", run_dir / "resources.json",
                    run_dir / "epoch_8.pt"], key, "gpu")
        val = Path(spec["validation_scores"])
        score = job("validation", [train], [val, val.with_suffix(".json")], key, "gpu")
        selection.append(job("select", [score], [spec["lock"]], key))
    lock = job("lock", selection, [OUT / "validation_locks.json", OUT / "specs.json"])
    history = []
    for key, item in members.items():
        score = Path(item["spec"]["test_scores"])
        history.append(job("history", [lock], [score, score.with_suffix(".json")], key, "gpu"))
    job("report", history, [OUT / "report/complete.json", OUT / "report/results.md"])
    worker.validate_jobs(worker.original.scan_jobs(WORKER) + jobs)
    worker.write(OUT / "jobs.json", jobs)


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        import durable_research_worker as worker

        if not (OUT / "jobs.json").is_file():
            prepare(worker)
        for spec in worker.read(OUT / "jobs.json"):
            worker.publish_job(WORKER, spec)
        print(OUT / "jobs.json", flush=True)
    else:
        run(*sys.argv[1:])
