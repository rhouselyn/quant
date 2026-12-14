"""Register CPU head training with the shared durable worker."""
import importlib.metadata
import re
import shutil
import sys

from register_rank_risk import ROOT, SCRIPTS, WORKER, sha, worker


def publish(attempt):
    assert re.fullmatch("a[0-9]{3}",attempt)
    out=ROOT/"outputs/direction_head_v1"/attempt
    source=out/"source"
    jobs_path=out/"jobs.json"
    prior=ROOT/"outputs/rank_risk_v1/a005"
    if not jobs_path.exists():
        source.mkdir(parents=True,exist_ok=False)
        frozen=worker.read(prior/"manifest.json")
        for name in ("run_rank_risk.py","rank_risk_parent.py"):
            file=prior/"source"/name
            assert sha(file)==frozen["files"][str(file)]
            shutil.copy2(file,source)
        for file in (SCRIPTS/"run_direction_head.py",SCRIPTS/"register_direction_head.py",
                     ROOT/"docs/research_20261202_direction_head_protocol.md"):
            shutil.copy2(file,source)
        outputs=ROOT/"outputs"
        roster=outputs/"bce_old_roster_vectors_v1"
        paths=[*source.iterdir(),roster/"dates.json",prior/"complete.json",prior/"validation_weeks.parquet",
               prior/"test_weeks.parquet",outputs/"bce_final_audit_v1/complete_calendar_signals.csv",
               outputs/"rank_risk_v1/a003/validation_calendar.csv",*(ROOT/"data/margin_eligibility").glob("*Q*.json")]
        for s in (42,43,44):
            paths += [roster/f"old_s{s}_data.npz",outputs/f"bce_resample_low_grid_v1/fixed_5_{s}.pt",
                      outputs/"directional_2018"/("features.npz" if s==42 else f"features_s{s}.npz")]
        for phase in ("validation","test"):
            folder=outputs/f"p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear"
            paths.extend(folder/(b+".parquet") for b in ("L20","S10","LS50"))
        ids={str(p):sha(p) for p in paths}
        for name,digest in ids.items():
            if name in frozen["files"]:
                assert digest==frozen["files"][name],name
        for name in ("test_weeks.parquet","validation_weeks.parquet"):
            assert ids[str(prior/name)]==worker.read(prior/"complete.json")["files"][name]
        manifest=out/"manifest.json"
        worker.write(manifest,dict(attempt=attempt,python=sys.version,files=ids,
                    versions={s:importlib.metadata.version(s) for s in ("numpy","torch","pandas","pyarrow")}))
        prefix="direction_head_"+attempt+"_"
        jobs=[]
        for stage in ("preflight","train_42","train_43","train_44","validation","history"):
            args=stage.split("_")
            command=[sys.executable,"-B","-u",str(source/"run_direction_head.py"),*args]
            if stage=="preflight":
                deps=["rank_risk_a005_history"]
                products=["ready.json",*[f"val_{s}.pt" for s in (42,43,44)]]
            elif args[0]=="train":
                deps=[prefix+"preflight"]
                products=[f"trained_{args[1]}.json",*[f"{k}_{args[1]}.pt" for k in ("LN","DERF","MIL","BRIER")]]
            elif stage=="validation":
                deps=[prefix+f"train_{s}" for s in (42,43,44)]
                products=["selection.json","validation_metrics.csv","validation_weeks.parquet","validation_logits.csv"]
            else:
                deps=[prefix+"validation"]
                products=["complete.json","test_metrics.csv","test_weeks.parquet","test_logits.csv"]
            jobs.append(dict(id=prefix+stage,priority=63,attempt="direction-head-"+attempt,
                        resource="cpu",cwd=str(source),hash_manifest=str(manifest),resume_safe=True,
                        commands=[command],needs_states=deps,outputs=[str(out/p) for p in products],
                        env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4")))
        worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
        worker.write(jobs_path,jobs)
    for job in worker.read(jobs_path):
        worker.publish_job(WORKER,job)
    print(jobs_path)


if __name__=="__main__":
    publish(sys.argv[1])
