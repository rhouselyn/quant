"""Publish isolated one-P6 genuine backbone updates and paired evaluation."""
import importlib.metadata
import shutil
import sys
from pathlib import Path

import durable_research_worker as worker
from register_single_p6_returns import BASE, ROOT, RUN, WORKER, sha

OUT=ROOT/"outputs/single_p6_joint_v1/a001"
SOURCE=OUT/"source"
FIRST=ROOT/"outputs/single_p6_returns_v1/a001"
PROTOCOL=ROOT/"docs/research_20261203_single_p6_joint_protocol.md"
PREFIX="single_p6_joint_a001_"


def prepare():
    SOURCE.mkdir(parents=True,exist_ok=True)
    for path in (FIRST/"source/single_p6_returns.py",FIRST/"source/replay_source.py",
                 ROOT/"scripts/single_p6_joint_fit.py",Path(__file__),PROTOCOL):
        shutil.copy2(path,SOURCE)
    shutil.copytree(FIRST/"source/quant_mvp",SOURCE/"quant_mvp",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copy2(FIRST/"reference.json",OUT/"reference.json")
    src=sorted(p for p in SOURCE.rglob("*") if p.is_file())
    initial=[RUN/n for n in ("epoch_8.pt","config.yaml","preprocessing.json")]
    train=BASE/"snapshots/BQ_F0_r2"
    train_files=[train/n for n in ("weekly.parquet","labels.parquet","universe.csv","market_features.csv","manifest.json")]
    jobs=[]
    def job(name,args,device,paths,parents,outputs):
        manifest=OUT/(name+"_manifest.json")
        worker.write(manifest,dict(python=sys.version,stage=name,versions={k:importlib.metadata.version(k)
                     for k in ("numpy","pandas","torch","pyarrow","PyYAML")},
                     files={str(f):sha(f) for f in sorted(set(src+paths))}))
        jobs.append(dict(id=PREFIX+name,priority=67,resource=device,attempt="single-p6-joint-a001",cwd=str(SOURCE),
              hash_manifest=str(manifest),resume_safe=True,env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=str(SOURCE),
              PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2"),
              commands=[[sys.executable,"-B","-u",str(SOURCE/"single_p6_joint_fit.py"),*args]],
              needs_states=parents,outputs=[str(OUT/p) for p in outputs]))
    job("preflight_cpu",["cpu"],"cpu",[],["single_p6_law_a001_history"],["cpu.json"])
    job("preflight_gpu",["gpu"],"gpu",initial+train_files,[jobs[-1]["id"]],["gpu.json"])
    for arm in ("diag","joint"):
        job("fit_"+arm,["fit",arm],"gpu",initial+train_files,[PREFIX+"preflight_gpu"],[arm+"_training.pt",arm+"_fit.json"])
    for phase in ("validation","history"):
        raw=BASE/"standard_v1/snapshots"/phase
        scores=[raw/n for n in ("weekly.parquet","universe.csv","market_features.csv","manifest.json")]
        parents=[]
        for arm in ("native","diag","joint"):
            dep=[PREFIX+("preflight_gpu" if arm=="native" else "fit_"+arm)]
            if phase=="history": dep.append(PREFIX+"validation")
            stage=phase+"_"+arm
            job("score_"+stage,["score",arm,phase],"gpu",initial+scores,dep,[stage+"/index.json"])
            parents.append(jobs[-1]["id"])
        job(phase,["evaluate",phase],"cpu",scores+[raw/"labels.parquet",raw/"sessions.parquet",
            OUT/"reference.json",BASE/"replay_inputs_full/raw_open.parquet",BASE/"replay_inputs_full/eligibility.parquet"],parents,
            ["validation_metrics.csv","validation_lock.json"] if phase=="validation" else ["complete.json"])
    worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
    worker.write(OUT/"jobs.json",jobs)


if __name__=="__main__":
    if not (OUT/"jobs.json").exists():
        prepare()
    for stage in worker.read(OUT/"jobs.json"):
        worker.publish_job(WORKER,stage)
    print(OUT/"jobs.json",flush=True)
