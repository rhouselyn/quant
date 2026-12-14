"""Publish and execute the paired reward x distillation experiment."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PARENT = ROOT / "outputs/allocflow_transfer_small_v1/a004"
OUT = ROOT / "outputs/allocflow_reward_factor_v1/a001"
CENTRAL = ROOT / "outputs/research_worker_v1"
FACTOR = "allocflow_factor_a001_"
PROTOCOL = "docs/research_20261211_allocflow_factor_protocol.md"
SOURCE_FILES = ["scripts/run_allocflow_factor.py", "scripts/allocflow_fixed_reward.py",
                "scripts/allocflow_factor_train.py", "scripts/allocflow_factor_evaluate.py",
                "tests/test_allocflow_fixed_reward.py", "tests/test_allocflow_factor_train.py", PROTOCOL]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main(args):
    sys.path.insert(0, str(CENTRAL / "host_a003"))
    import durable_research_worker as worker
    action = args[0]
    if action == "publish":
        jobs_file = OUT / "jobs.json"
        if jobs_file.exists():
            for path, digest in read(OUT / "manifest.json")["files"].items():
                assert sha(Path(path)) == digest
            for job in read(jobs_file):
                worker.publish_job(CENTRAL, job)
            return
        source = OUT / "source"
        members = dict(read(PARENT / "manifest.json")["files"])
        for rel in SOURCE_FILES:
            dst = source / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
            members[str(dst)] = sha(dst)
        for p in (ROOT / "data/ashare_v2/calendar/sina_trade_dates.parquet",
                  PARENT / "manifest.json", PARENT / "complete.json", PARENT / "train_panel.npz",
                  PARENT / "validation_panel.npz", PARENT / "fixed_validation_weeks.parquet",
                  PARENT / "fixed_validation.json", PARENT / "jobs.json",
                  *[PARENT / (phase+"_panel.json") for phase in ("train","validation")],
                  *[PARENT / f"{s}_FLOW_{seed}.{ext}" for s in "LS" for seed in (42,43) for ext in ("json","pt")]):
            members[str(p)]=sha(p)
        worker.write(OUT / "manifest.json", dict(files=members, python=sys.version,
                     versions={pkg:version(pkg) for pkg in ("torch","numpy","pandas","pyarrow","PyYAML","psutil")}))
        jobs=[]
        def add(name, argv, needs, products):
            jobs.append(dict(id=FACTOR+name,attempt="allocflow-reward-factor-a001",priority=63,
                 resource="cpu",cwd=str(source),hash_manifest=str(OUT/"manifest.json"),resume_safe=True,
                 commands=[[sys.executable,"-B","-u",str(source/"scripts/run_allocflow_factor.py"),*argv]],
                 env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1"),
                 needs_states=needs,outputs=[str(OUT / f) for f in products]))
        add("preflight",["preflight"],["allocflow_transfer_a004_report"],["preflight.json"])
        for side in "LS":
            for seed in (42,43):
                for reward in ("sixweek","sharpe"):
                    for opd in (0,1):
                        stem=f"{side}_{reward}_{'OPD' if opd else 'NOOPD'}_{seed}"
                        add(stem,["train",side,str(seed),reward,str(opd)],[FACTOR+"preflight"],[stem+".json",stem+".pt"])
        add("evaluate",["evaluate"],[j["id"] for j in jobs[1:]],
            ["result.json","metrics.csv","contrasts.csv","weeks.parquet","targets.parquet","events.parquet"])
        worker.validate_jobs(worker.original.scan_jobs(CENTRAL)+jobs)
        worker.write(jobs_file,jobs)
        for job in jobs:
            worker.publish_job(CENTRAL,job)
        return
    if action=="preflight":
        source=Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable,"-B","-m","pytest","-p","no:cacheprovider","-q",
                        *[str(source/f) for f in SOURCE_FILES if f.startswith("tests/")]],check=True,cwd=source)
        from allocflow_factor_evaluate import selfcheck
        selfcheck()
        parent=read(PARENT/"complete.json")
        assert parent["stage"]=="complete" and parent["active_sides"]==["L","S"]
        for name,digest in parent["files"].items():
            assert sha(PARENT/name)==digest
        import copy
        import torch
        import allocflow_factor_train as trainer
        import allocflow_fixed_reward as fixed
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        runtime=fixed.load_runtime(ROOT)
        panel=runtime.load_panel("train")
        coverage, checks={},{}
        for side in "LS":
            paths=fixed.build_return_paths(ROOT,panel,side)
            assert paths["eligible"].all() and paths["coverage"]["registered"]=={"L":148,"S":187}[side]
            runtime.fixed_paths[side]=paths
            coverage[side]=paths["coverage"]
            warms,teacher=runtime.teachers(panel,side)
            for seed in (42,43):
                _,old=trainer._validate_parent(PARENT,side,seed,sha(PARENT/"train_panel.npz"))
                head=runtime.policy.PolicyHead("FLOW")
                head.load_state_dict(old["il"])
                ref=copy.deepcopy(head).eval().requires_grad_(False)
                for reward in ("sixweek","sharpe"):
                    for opd in (False,True):
                        loss,signal,_,_=trainer._draw_loss(runtime,fixed,head,ref,panel,paths["starts"],warms,teacher,side,seed,reward,opd,0)
                        head.zero_grad()
                        loss.backward()
                        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                        assert torch.isfinite(loss) and torch.isfinite(norm) and norm>0
                        checks[trainer.arm_name(side,seed,reward,opd)]=dict(loss=loss.item(),gradient_norm=norm.item(),opd_signal=signal)
        worker.write(OUT/"preflight.json",dict(passed=True,parent=sha(PARENT/"complete.json"),coverage=coverage,checks=checks))
        return
    if action=="train":
        from allocflow_factor_train import train
        train(ROOT,OUT,args[1],int(args[2]),args[3],bool(int(args[4])))
    elif action=="evaluate":
        from allocflow_factor_evaluate import evaluate
        evaluate(ROOT,OUT)
    else:
        raise ValueError(action)


if __name__=="__main__":
    main(sys.argv[1:])
