"""Publish the conditional return law experiment using sealed single-P6 exports."""
import importlib.metadata
import shutil
import sys
from pathlib import Path

import durable_research_worker as worker
from register_single_p6_returns import BASE, ROOT, RUN, WORKER, sha

OUT = ROOT/"outputs/single_p6_law_v1/a001"
PARENT = ROOT/"outputs/single_p6_returns_v1/a001"
SOURCE = OUT/"source"
PROTOCOL = ROOT/"docs/research_20261203_single_p6_law_protocol.md"


def prepare():
    assert worker.read(WORKER/"queue/state/single_p6_returns_a001_history.json")["state"] == "done"
    assert worker.read(PARENT/"complete.json")["passed"] == []
    SOURCE.mkdir(parents=True,exist_ok=True)
    for name in ("single_p6_returns.py","replay_source.py"):
        shutil.copy2(PARENT/"source"/name,SOURCE)
    shutil.copytree(PARENT/"source/quant_mvp",SOURCE/"quant_mvp",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for path in (ROOT/"scripts/single_p6_conditional_law.py",Path(__file__),PROTOCOL):
        shutil.copy2(path,SOURCE)
    inputs = sorted(p for p in SOURCE.rglob("*") if p.is_file())
    def cache(phase):
        loc = PARENT/phase
        parts = worker.read(loc/"index.json")["parts"]
        files=[loc/"index.json"]
        for name in parts:
            path=loc/name
            assert worker.read(path.with_suffix(".json"))["sha256"]==sha(path)
            files.extend([path,path.with_suffix(".json")])
        return files
    jobs=[]
    def submit(name,files,outputs,parents,resource="cpu"):
        manifest=OUT/(name+"_manifest.json")
        worker.write(manifest,dict(python=sys.version,stage=name,versions={k:importlib.metadata.version(k) for k in ("torch","numpy","pandas","pyarrow","scipy","PyYAML")},
                                   files={str(path):sha(path) for path in sorted(set(inputs+files))}))
        jobs.append(dict(id="single_p6_law_a001_"+name,priority=66,attempt="single-p6-law-a001",resource=resource,
                    cwd=str(SOURCE),hash_manifest=str(manifest),resume_safe=True,
                    commands=[[sys.executable,"-B","-u",str(SOURCE/"single_p6_conditional_law.py"),name]],
                    needs_states=parents,outputs=[str(OUT/o) for o in outputs],env=dict(QUANT_PROJECT_ROOT=str(ROOT),
                    PYTHONPATH=str(SOURCE),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")))
    submit("preflight",[],["preflight.json"],["single_p6_returns_a001_history"])
    submit("fit",cache("train")+[BASE/"snapshots/BQ_F0_r2/labels.parquet"],["fit.json","law.npz"],[jobs[-1]["id"]])
    for phase in ("validation","history"):
        raw=BASE/"standard_v1/snapshots"/phase
        extra=cache("validation") if phase=="validation" else []
        if phase=="history":
            submit("encode_history",[RUN/n for n in ("config.yaml","preprocessing.json","epoch_8.pt")]+
                   [raw/n for n in ("market_features.csv","universe.csv","weekly.parquet")],["history/index.json"],[jobs[-1]["id"]],"gpu")
        submit(phase,extra+[raw/n for n in ("weekly.parquet","labels.parquet","sessions.parquet","manifest.json")]+
               [BASE/"replay_inputs_full/raw_open.parquet",BASE/"replay_inputs_full/eligibility.parquet",
                PARENT/"fit.json",PARENT/"reference.json"],
               ["validation_lock.json","validation_metrics.csv"] if phase=="validation" else ["complete.json"],[jobs[-1]["id"]])
    worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
    worker.write(OUT/"jobs.json",jobs)


if __name__=="__main__":
    if not (OUT/"jobs.json").exists():
        prepare()
    for job in worker.read(OUT/"jobs.json"):
        worker.publish_job(WORKER,job)
    print(OUT/"jobs.json",flush=True)
