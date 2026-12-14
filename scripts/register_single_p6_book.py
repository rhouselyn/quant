"""Seal the book-observation experiment and publish its exact worker dependencies."""
import importlib.metadata
import shutil
import sys
from pathlib import Path

import durable_research_worker as worker
from register_single_p6_returns import BASE, ROOT, RUN, WORKER, sha

FIRST=ROOT/"outputs/single_p6_returns_v1/a001"
OUT=ROOT/"outputs/single_p6_book_v1/a001"
SRC=OUT/"source"


def prepare():
    SRC.mkdir(parents=True,exist_ok=True)
    for path in [FIRST/"source/single_p6_returns.py",FIRST/"source/replay_source.py",Path(__file__),
                 ROOT/"scripts/single_p6_book.py",ROOT/"docs/research_20261203_single_p6_book_protocol.md"]:
        shutil.copy2(path,SRC)
    shutil.copytree(FIRST/"source/quant_mvp",SRC/"quant_mvp",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copy2(FIRST/"reference.json",OUT/"reference.json")
    jobs=[]
    def register(name,files,output,resource="cpu"):
        paths=set(files)|{p for p in SRC.rglob("*") if p.is_file()}
        manifest=OUT/(name+"_manifest.json")
        worker.write(manifest,dict(stage=name,python=sys.version,versions={k:importlib.metadata.version(k) for k in ("numpy","torch","scipy","pandas","pyarrow","PyYAML")},
                                   files={str(p):sha(p) for p in sorted(paths)}))
        deps=[jobs[-1]["id"]] if jobs else ["single_p6_joint_a001_history"]
        jobs.append(dict(id="single_p6_book_a001_"+name,priority=67,resource=resource,attempt="single-p6-book-a001",
                    cwd=str(SRC),hash_manifest=str(manifest),resume_safe=True,needs_states=deps,outputs=[str(OUT/o) for o in output],
                    commands=[[sys.executable,"-B","-u",str(SRC/"single_p6_book.py"),name]],
                    env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=str(SRC),PYTHONDONTWRITEBYTECODE="1",
                             OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")))
    def cache(phase):
        directory=FIRST/phase
        files=[directory/"index.json"]
        for n in worker.read(files[0])["parts"]:
            path=directory/n
            assert worker.read(path.with_suffix(".json"))["sha256"]==sha(path)
            files.extend([path,path.with_suffix(".json")])
        return files
    register("preflight",[],["preflight.json"])
    train=BASE/"snapshots/BQ_F0_r2"
    register("fit",cache("train")+[train/"weekly.parquet",train/"labels.parquet"],["fit.json"])
    for phase in ("validation","history"):
        d=BASE/"standard_v1/snapshots"/phase
        if phase=="history":
            register("encode_history",[RUN/n for n in ("epoch_8.pt","config.yaml","preprocessing.json")]+
                     [d/n for n in ("weekly.parquet","universe.csv","market_features.csv")],["history/index.json"],"gpu")
        files=cache(phase) if phase=="validation" else []
        register(phase,files+[d/n for n in ("weekly.parquet","labels.parquet","sessions.parquet","manifest.json")]+
                 [OUT/"reference.json",BASE/"replay_inputs_full/raw_open.parquet",BASE/"replay_inputs_full/eligibility.parquet"],
                 ["validation_metrics.csv","validation_lock.json"] if phase=="validation" else ["complete.json"])
    worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
    worker.write(OUT/"jobs.json",jobs)


if __name__=="__main__":
    if not (OUT/"jobs.json").exists():prepare()
    for job in worker.read(OUT/"jobs.json"):worker.publish_job(WORKER,job)
    print(OUT/"jobs.json",flush=True)
