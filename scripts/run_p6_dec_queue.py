"""Freeze and publish the December P6 validation batch to the installed durable worker."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PARENT = ROOT / "outputs/p6_muon_seeds_v1"
ORIGINAL = ROOT / "outputs/optimizer_activation_v1/frozen_source"
WORKER = ROOT / "outputs/research_worker_v1"
BATCH = ROOT / "outputs/p6_dec_design_v1"
DATA = ROOT / "outputs/dataset_v2"
TRAIN = DATA / "snapshots/BQ_F0_r2"
VAL = DATA / "standard_v1/snapshots/validation"
TAPE = DATA / "replay_inputs_full/raw_open.parquet"
ELIG = TAPE.with_name("eligibility.parquet")
MARKET = ("B", "C", "D", "M2", "M3", "T2", "T1")
WIDTH = ("E64", "Q32MATH", "Q40", "V40", "SERIAL", "E128", "F416", "F421", "F432", "SERIAL_ID")
REQUIRES = dict(T1="T2", E128="E64", F416="Q40", F421="Q40", F432="SERIAL", SERIAL_ID="SERIAL")
MATH_ARMS = {"Q40", "V40", "F416", "F421"}
SEED_ARMS = ("B", "C", "D", "M2", "M3", "T2", "E64", "SERIAL", "Q32MATH", "Q40", "V40")


def read(p):
    return Path(p).read_text(encoding="utf8")


def obj(p):
    return json.loads(read(p))


def note(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def control(seed):
    return next(row for row in obj(PARENT / "specs.json")
                if row["arm"] == "P6_MUON_SQRELU" and row["seed"] == seed)


def jobkey(group, attempt, stage, arm="", seed=42):
    return "_".join(filter(None, ("p6dec", group, attempt, arm.lower(), str(seed) if arm else "", stage)))


def expand_gate(out, arm, seed):
    def passed(name, s):
        return obj(out / name / f"s{s}/complete.json").get("eligible") is True
    if seed == 42:
        return arm not in REQUIRES or passed(REQUIRES[arm], 42)
    if arm == "Q32MATH":
        return any(expand_gate(out, name, seed) for name in ("Q40", "V40"))
    if seed in (43, 44):
        return passed(arm, 42)
    if not passed(arm, 42):
        return False
    reports = [obj(out / arm / f"s{s}/complete.json") for s in (42, 43, 44)]
    for fee in ("10", "30"):
        deltas = [r["locked_s10_delta_bps"][fee] for r in reports]
        if sum(deltas) <= 0 or sum(v > 0 for v in deltas) < 2:
            return False
    return True


def run(args):
    out = BATCH / args.group / args.attempt
    src = out / "source"
    here = out / args.arm / f"s{args.seed}"
    run_dir = here / f"runs/research_DEC_{args.arm}_F0_s{args.seed}_a1"
    stage, arm, seed = args.action, args.arm, args.seed
    score = here / "validation.parquet"
    lock = here / "selection/lock.json"
    def child(script, *argv):
        subprocess.run([sys.executable, "-B", "-u", str(src / "scripts" / script), *map(str, argv)],
                       cwd=src, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if stage in ("cpu", "cuda"):
        import torch
        torch.set_num_threads(3)
        parent_run = Path(control(42)["run"])
        if args.group == "market":
            from p6_dec_market import preflight
            result = preflight(src, parent_run, stage)
        else:
            from p6_dec_width import verify_width
            result = verify_width(src, parent_run, stage)
        note(out / f"{stage}.json", result)
        return
    if stage == "audit":
        child("p6_dec_audit.py", "--root", ROOT, "--source", src, "--out", out / "parent_audit")
        return
    if stage == "long":
        child("p6_dec_long.py", "--root", ROOT, "--out", out / "replay")
        return
    if stage == "factorial":
        from p6_dec_compare import factorial
        factorial(out)
        return
    allow = expand_gate(out, arm, seed)
    if not allow:
        receipt = dict(arm=arm, seed=seed, status="skipped_by_validation_gate", eligible=False)
        note(here / (f"{stage}_receipt.json" if stage != "compare" else "complete.json"), receipt)
        return
    os.environ["P6_DEC_ARM"] = arm
    if stage == "train":
        import torch
        state = run_dir / "training_state.pt"
        completed = torch.load(state, weights_only=True, map_location="cpu")["completed_epochs"] if state.exists() else 0
        if completed < 8 or not (run_dir / "resources.json").exists():
            child("run_weekly_architecture.py", "train", "--root", here, "--dev-data", TRAIN, "--cfg", here/"candidate.yaml",
                  "--run", run_dir, "--device", "cuda", *(["--resume"] if completed else []))
        assert torch.load(state, weights_only=True, map_location="cpu")["completed_epochs"] == 8
        files = [run_dir / f"epoch_{e}.pt" for e in range(1, 9)] + [state, run_dir / "resources.json"]
    elif stage == "score":
        partial = score.with_name("stage_validation.parquet")
        if not score.with_suffix(".json").exists():
            if not partial.exists() or not partial.with_suffix(".json").exists():
                partial.unlink(missing_ok=True)
                partial.with_suffix(".json").unlink(missing_ok=True)
                child("score_dataset_standard.py", "validation", "--run", run_dir, "--snapshot", VAL,
                      "--out", partial, "--device", "cuda")
            assert sha(partial) == obj(partial.with_suffix(".json"))["scores_sha256"]
            partial.replace(score)
            partial.with_suffix(".json").replace(score.with_suffix(".json"))
        assert sha(score) == obj(score.with_suffix(".json"))["scores_sha256"]
        files = [score, score.with_suffix(".json")]
    elif stage == "select":
        if not lock.exists():
            child("evaluate_dataset_three_year.py", "select", "--run", run_dir, "--snapshot", VAL,
                  "--out", lock.parent, "--scores", score, "--tape", TAPE, "--eligibility", ELIG)
        assert obj(lock)["validation_scores_sha256"] == sha(score) and obj(lock)["validation_weeks"] == 153
        files = [lock]
    elif stage == "compare":
        from p6_dec_compare import compare
        compare(ROOT, out, arm, seed)
        assert isinstance(obj(here / "complete.json")["eligible"], bool)
        return
    else:
        raise ValueError(stage)
    note(here / f"{stage}_receipt.json", dict(arm=arm, seed=seed, status="executed",
                                               files={str(f): sha(f) for f in files}))


def prepare(group, attempt):
    import durable_research_worker as worker
    out = BATCH / group / attempt
    src = out / "source"
    manifest = out / "input_manifest.json"
    registered = out / "jobs.json"
    if registered.exists():
        return obj(registered)
    if any((WORKER / "queue/inbox").glob(f"p6dec_{group}_{attempt}_*.json")):
        raise RuntimeError("published attempt needs its original job manifest")
    src.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ORIGINAL, src, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    old = obj(ORIGINAL.parent / "frozen_manifest.json")["frozen_files"]
    for f, h in old.items():
        assert sha(src / f) == h, f
    owned = ["run_p6_dec_queue.py"]
    if group in ("market", "width"):
        owned += ["p6_dec_compare.py", "p6_dec_" + group + ".py"]
        if group == "market":
            from p6_dec_market import patch_source
        else:
            from p6_dec_width import patch_source
        patch_source(src)
    elif group == "audit":
        owned.append("p6_dec_audit.py")
    else:
        owned.append("p6_dec_long.py")
    for f in owned:
        shutil.copy2(ROOT / "scripts" / f, src / "scripts" / f)
    for f in ("research_20261210_p6_dec_queue_protocol.md", "research_20261210_p6_market_capacity_long_tail_mlp_review.md"):
        shutil.copy2(ROOT / "docs" / f, src / f)
    files = set(filter(Path.is_file, src.rglob("*")))
    files.update([PARENT / "specs.json", PARENT / "rule_lock.json", PARENT / "report/metrics.csv",
                  PARENT / "report/weekly.parquet", PARENT / "report/complete.json", TAPE, ELIG])
    for directory in (TRAIN, VAL):
        files.add(directory / "manifest.json")
        files.update(directory / f for f in obj(directory / "manifest.json")["files"])
    arms = MARKET if group == "market" else WIDTH
    seeds = (42, 43, 44, 45, 46) if group in ("market", "width") else (42,)
    for s in seeds:
        ref = control(s)
        base = Path(ref["run"])
        scores = Path(ref["validation_scores"])
        files.update([scores, scores.with_suffix(".json"), Path(ref["lock"])])
        files.update(base / f for f in ("config.yaml", "preprocessing.json", "train_verification.json",
                                        "training_metrics.csv", "distribution.json", "training_state.pt"))
        files.update(base / f"epoch_{n}.pt" for n in range(1, 9))
        if group in ("market", "width"):
            for arm in arms:
                if s != 42 and arm not in SEED_ARMS:
                    continue
                here = out / arm / f"s{s}"
                here.mkdir(parents=True, exist_ok=True)
                cfg = yaml.safe_load(read(base / "config.yaml"))
                cfg["p6_dec_arm"] = arm
                cfg["source_sha256"] = hashlib.sha256("".join(sha(p) for p in sorted((src/"src/quant_mvp").glob("*.py"))).encode()).hexdigest()
                (here / "candidate.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
                shutil.copy2(PARENT / "base_dev.yaml", here / "base_dev.yaml")
                files.update([here / "candidate.yaml", here / "base_dev.yaml"])
    if group == "long":
        from p6_dec_long import input_paths
        files.update(input_paths(ROOT))
    original_inputs = obj(PARENT / "input_manifest.json")["files"]
    hashes = {str(p): sha(p) for p in sorted(files)}
    for p, actual in hashes.items():
        if p in original_inputs:
            assert original_inputs[p] == actual, p
    note(manifest, dict(files=hashes, python=sys.version, versions={p: importlib.metadata.version(p)
                        for p in ("numpy", "pandas", "torch", "PyYAML", "scipy", "scikit-learn", "pyarrow")}))
    jobs = []
    def key(stage, arm="", seed=42):
        return jobkey(group, attempt, stage, arm, seed)
    def add(stage, deps, products, arm="", seed=42, priority=72):
        jobs.append(dict(id=key(stage, arm, seed), attempt=f"p6-dec-{group}-{attempt}", priority=priority,
                         resource="gpu" if stage in ("cuda", "train", "score") else "cpu",
                         cwd=str(src), hash_manifest=str(manifest), resume_safe=True,
                         needs_states=deps, outputs=[str(p) for p in products],
                         env=dict(QUANT_PROJECT_ROOT=str(ROOT), PYTHONPATH=os.pathsep.join(map(str,(src/"src",src/"scripts"))),
                                  PYTHONDONTWRITEBYTECODE="1", USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"),
                         commands=[[sys.executable,"-B","-u",str(src/"scripts/run_p6_dec_queue.py"),stage,
                                    "--group",group,"--attempt",attempt,"--arm",arm,"--seed",str(seed)]]))
    if group == "audit":
        add("audit", [], [out / "parent_audit/receipt.json"], priority=58)
    elif group == "long":
        add("long", [], [out / "replay/q3_complete.json"], priority=70)
    else:
        add("cpu", [], [out/"cpu.json"], priority=59)
        add("cuda", [key("cpu")], [out/"cuda.json"], priority=60)
        for seed in seeds:
            for n, arm in enumerate(arms):
                if seed != 42 and arm not in SEED_ARMS:
                    continue
                here = out / arm / f"s{seed}"
                deps = [key("cuda")]
                if seed == 42 and arm in REQUIRES:
                    deps.append(key("compare", REQUIRES[arm]))
                if seed != 42:
                    refs = ("Q40", "V40") if arm == "Q32MATH" else (arm,)
                    deps += [key("compare", ref, s) for ref in refs for s in ((42,) if seed < 45 else (42,43,44))]
                for stage in ("train", "score", "select", "compare"):
                    if stage == "compare" and arm in MATH_ARMS:
                        deps.append(key("compare", "Q32MATH", seed))
                    products = [here/("complete.json" if stage == "compare" else f"{stage}_receipt.json")]
                    add(stage, deps, products, arm, seed, priority=72+n+(0 if group=="market" else 10)+(0 if seed==42 else 40+seed))
                    deps = [key(stage, arm, seed)]
        if group == "market":
            add("factorial", [key("compare", a) for a in ("B","C","D")], [out/"factorial.json"])
    worker.validate_jobs(worker.original.scan_jobs(WORKER) + jobs)
    note(registered, jobs)
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("--group", choices=("market","width","audit","long"), required=True)
    parser.add_argument("--attempt", default="a001")
    parser.add_argument("--arm", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.action in ("prepare", "publish"):
        import durable_research_worker as worker
        jobs = prepare(args.group, args.attempt)
        if args.action == "publish":
            for job in jobs:
                worker.publish_job(WORKER, job)
        print(args.action, args.group, len(jobs), flush=True)
    else:
        run(args)
