"""Replay all actually trained local December P6 members with their pre-existing locks."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "outputs/p6_dec_history_v1/local/a001"
PARENTS = ROOT / "outputs/p6_dec_design_v1"
MUON = ROOT / "outputs/p6_muon_seeds_v1"
DATA = ROOT / "outputs/dataset_v2"
HISTORY = DATA / "standard_v1/snapshots/history"
TAPE = DATA / "replay_inputs_full/raw_open.parquet"
ELIG = TAPE.with_name("eligibility.parquet")
WORKER = ROOT / "outputs/research_worker_v1"
PARENT_WEEK = MUON / "report/weekly.parquet"
FEES = ((10, .0835), (30, .12))
KEY = ["book", "fee", "date"]
ATTEMPT = "p6-local-history-a001"


def obj(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".writing")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def table(p, frame):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".writing")
    if p.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    tmp.replace(p)


def folder(row):
    return OUT / "members" / f"{row['arm']}_s{row['seed']}"


def identify():
    rows, skipped = [], []
    parents = [PARENTS / "market/a001", PARENTS / "width/a001", PARENTS / "width/a002_serial_id"]
    for parent in parents:
        for path in sorted(parent.glob("*/s*/select_receipt.json")):
            receipt = obj(path)
            here = path.parent
            if receipt["status"] == "skipped_by_validation_gate":
                skipped.append(dict(group=parent.parent.name, arm=receipt["arm"], seed=receipt["seed"],
                                    why=receipt["status"], receipt=str(path)))
                assert not (here / "selection/lock.json").exists()
                continue
            lock = here / "selection/lock.json"
            assert receipt["files"][str(lock)] == sha(lock)
            arm, seed = receipt["arm"], receipt["seed"]
            run = here / f"runs/research_DEC_{arm}_F0_s{seed}_a1"
            rows.append(dict(group=parent.parent.name, arm=arm, seed=seed, run=str(run), lock=str(lock),
                             source=str(parent/"source"), val=str(here/"validation.parquet"), parent=str(parent)))
    assert {Path(r["lock"]) for r in rows} == {p for d in parents for p in d.glob("*/s*/selection/lock.json")}
    needed = {r["seed"] for r in rows}
    for r in obj(MUON / "specs.json"):
        if r["arm"] == "P6_MUON_SQRELU" and r["seed"] in needed:
            rows.append(dict(group="control", arm="A", seed=r["seed"], run=r["run"], lock=r["lock"],
                             source=str(ROOT/"outputs/optimizer_activation_v1/frozen_source"),
                             val=r["validation_scores"], scores=r["test_scores"], parent=str(MUON)))
    assert len(rows) == len({(r["arm"],r["seed"]) for r in rows})
    for r in rows:
        if r["arm"] != "A":
            r["scores"] = str(folder(r) / "scores.parquet")
    return dict(rows=rows, skipped=skipped, bridges=[dict(arm="PARALLEL",status="algebraic equivalence; no independently trained lock"),
                  dict(arm="M1",status="frozen-output intervention; separate audit")],
                scope="All local locked models irrespective of validation gate. Original own L/S windows; 297 exposed historical weeks. Direct L20, S10, LS50; no new checkpoint selection or refit.")


def activate(source):
    source = Path(source)
    sys.path[:0] = list(map(str, (source / "scripts", source / "src")))


def lock_check(row):
    run, val, lockp = (Path(row[k]) for k in ("run","val","lock"))
    lock = obj(lockp)
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    assert (cfg.get("p6_dec_arm","A"),cfg["seed"]) == (row["arm"],row["seed"])
    assert lock["validation_weeks"] == 153 and lock["validation_end"] == "2020-12-25"
    assert sha(val) == lock["validation_scores_sha256"] and lock["seed"] == row["seed"]
    for f, field in (("config.yaml","config_sha256"),("preprocessing.json","preprocessing_sha256")):
        assert sha(run/f) == lock[field]
    assert lock["epochs"] == sorted(set(lock["long_epochs"] + lock["short_epochs"]))
    for e in lock["epochs"]:
        assert sha(run/f"epoch_{e}.pt") == lock["checkpoint_sha256"][str(e)]
    return lock


def cache():
    rows = obj(OUT/"inventory.json")["rows"]
    for row in rows:
        lock_check(row)
    activate(rows[0]["source"])
    import evaluate_dataset_three_year as replay
    snap = replay.snapshot(HISTORY)
    grid, schedule, elig_sha = replay.phase_proxy(HISTORY, snap, TAPE, ELIG, phase="test")
    assert len(schedule)==297 and str(schedule.date.iloc[0].date())=="2021-01-08" and str(schedule.date.iloc[-1].date())=="2026-10-23"
    table(OUT/"schedule.parquet", schedule)
    table(OUT/"grid.parquet", grid)
    save(OUT/"preflight.json",dict(locks=len(rows),snapshot=snap["snapshot_id"],eligibility_sha=elig_sha,
                                   grid=sha(OUT/"grid.parquet"),schedule=sha(OUT/"schedule.parquet")))


def score(row):
    src = Path(row["source"])
    assert os.environ["P6_DEC_ARM"] == row["arm"]
    lock = lock_check(row)
    path = Path(row["scores"])
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name("pending.parquet")
    if not path.with_suffix(".json").exists():
        # A completed temporary bundle is reusable even if interrupted between the two publishes.
        if not path.exists():
            if not pending.exists() or not pending.with_suffix(".json").exists():
                pending.unlink(missing_ok=True)
                pending.with_suffix(".json").unlink(missing_ok=True)
                subprocess.run([sys.executable,"-B","-u",str(src/"scripts/score_dataset_standard.py"),"test",
                    "--run",row["run"],"--snapshot",str(HISTORY),"--lock",row["lock"],"--out",str(pending),
                    "--device","cuda"],cwd=src,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            assert sha(pending)==obj(pending.with_suffix(".json"))["scores_sha256"]
            pending.replace(path)
        assert sha(path)==obj(pending.with_suffix(".json"))["scores_sha256"]
        pending.with_suffix(".json").replace(path.with_suffix(".json"))
    check_scores(row, lock)


def check_scores(row, lock):
    path=Path(row["scores"])
    meta=obj(path.with_suffix(".json"))
    assert meta["stage"]=="test" and meta["snapshot_id"]==obj(HISTORY/"manifest.json")["snapshot_id"]
    assert meta["epochs"]==lock["epochs"] and meta["checkpoint_sha256"]==lock["checkpoint_sha256"]
    assert meta["lock_sha256"]==sha(row["lock"]) and meta["scores_sha256"]==sha(path)
    assert all(meta[k]==lock[k] for k in ("config_sha256","preprocessing_sha256","score_semantics","distribution_family","mean_variant"))


def replay_member(row):
    activate(PARENTS/"market/a001/source")
    import evaluate_dataset_three_year as replay
    from p6_dec_compare import fused_score
    out=folder(row)
    lock=lock_check(row)
    check_scores(row,lock)
    cache_meta=obj(OUT/"preflight.json")
    for name in ("grid","schedule"):
        assert sha(OUT/f"{name}.parquet")==cache_meta[name]
    scores=pd.read_parquet(row["scores"],columns=["date","symbol","epoch","score","mu_log","available"])
    scores["date"]=pd.to_datetime(scores.date)
    assert not scores.duplicated(["date","symbol","epoch"]).any() and sorted(scores.epoch.unique())==lock["epochs"]
    assert np.array_equal(scores.score,scores.mu_log,equal_nan=True) and np.array_equal(scores.available,np.isfinite(scores.score))
    dates=scores.date.unique()
    assert len(scores)==len(dates)*580*len(lock["epochs"]) and scores.date.min()==pd.Timestamp("2021-01-08")
    grid=pd.read_parquet(OUT/"grid.parquet")
    cal=pd.read_parquet(OUT/"schedule.parquet")
    legs=[fused_score(scores,lock[side+"_epochs"]) for side in ("long","short")]
    frame=replay.score_pair(grid,*legs,cal)
    weeks=[]
    for book in ("L20","S10","LS50"):
        for fee,borrow in FEES:
            w,_=replay.run_book(frame,cal,replay.SCOPES[book],fee,borrow)
            weeks.append(w.assign(group=row["group"],arm=row["arm"],seed=row["seed"],mode="locked",book=book,fee=fee,borrow_annual=borrow))
    result=pd.concat(weeks,ignore_index=True)
    assert len(result)==297*6 and not result.duplicated(KEY).any() and np.isfinite(result.net).all()
    np.testing.assert_allclose(result.net,result.gross_ret-result.trading_cost-result.borrow_cost,rtol=0,atol=1e-12)
    residual={}
    if row["arm"]=="A":
        old=pd.read_parquet(PARENT_WEEK, filters=[("phase","=","test"),("arm","=","P6_MUON_SQRELU"),("seed","=",row["seed"]),("ensemble","=",False)])
        old["date"]=pd.to_datetime(old.date)
        x=result.set_index(KEY).sort_index()
        y=old.rename(columns={"trade_bps":"fee"}).set_index(KEY).sort_index()
        assert x.index.equals(y.index)
        for col in ("net","gross_ret","trading_cost","borrow_cost","turnover"):
            residual[col]=float((x[col]-y[col]).abs().max())
            assert residual[col]<=1e-12, (col,residual[col])
    table(out/"weekly.parquet",result)
    save(out/"replay.json",dict(arm=row["arm"],seed=row["seed"],rows=len(result),weeks=297,
                                parent_max_error=residual,ledger_sha=sha(out/"weekly.parquet"),lock_sha=sha(row["lock"])))
    print("replayed",row["arm"],row["seed"],len(result),"weeks x books x fees",flush=True)


def report():
    activate(PARENTS/"market/a001/source")
    import evaluate_dataset_three_year as replay
    rows=obj(OUT/"inventory.json")["rows"]
    frames=[]
    for row in rows:
        p=folder(row)
        assert sha(p/"weekly.parquet")==obj(p/"replay.json")["ledger_sha"]
        frames.append(pd.read_parquet(p/"weekly.parquet"))
    weekly=pd.concat(frames,ignore_index=True)
    metrics=[]
    for case,g in weekly.groupby(["group","arm","seed","book","fee"],sort=True):
        for period,h in [("all",g),("through2025",g.loc[g.date.dt.year<=2025]),*g.groupby(g.date.dt.year)]:
            h=h.sort_values("date")
            metrics.append(dict(zip(["group","arm","seed","book","fee"],case),period=str(period),
                                cumulative=float(np.prod(1+h.net)-1),**replay.metrics(h)))
    table(OUT/"weekly.parquet",weekly)
    table(OUT/"metrics.csv",pd.DataFrame(metrics))
    save(OUT/"complete.json",dict(members=len(rows),weeks_per_member=297,weekly_rows=len(weekly),metrics_rows=len(metrics),
                                  files={f:sha(OUT/f) for f in ("weekly.parquet","metrics.csv","inventory.json","jobs.json")}))


def publish():
    import durable_research_worker as worker
    jobs_path=OUT/"jobs.json"
    if not jobs_path.exists():
        inventory=identify()
        rows=inventory["rows"]
        src=OUT/"source"
        src.mkdir(parents=True,exist_ok=True)
        runner=src/Path(__file__).name
        shutil.copy2(__file__,runner)
        save(OUT/"inventory.json",inventory)
        common={str(p):sha(p) for p in (runner,OUT/"inventory.json",HISTORY/"manifest.json",TAPE,ELIG,PARENT_WEEK)}
        common.update({str(HISTORY/name):h for name,h in obj(HISTORY/"manifest.json")["files"].items()})
        versions={k:importlib.metadata.version(k) for k in ("numpy","pandas","torch","pyarrow","pyyaml")}
        jobs=[]
        def add(stage,key,row,inputs,deps,products,priority,resource):
            manifest=OUT/"manifests"/(key+".json")
            save(manifest,dict(files=inputs,python=sys.version,versions=versions))
            source=Path(row["source"]) if row else PARENTS/"market/a001/source"
            env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=os.pathsep.join(map(str,(source/"src",source/"scripts"))),
                     PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",USE_TF="0",USE_FLAX="0")
            args=[sys.executable,"-B","-u",str(runner),stage]
            if row:
                args.extend([row["arm"],str(row["seed"])])
                if row["arm"]!="A":
                    env["P6_DEC_ARM"]=row["arm"]
            jobid="p6hist_local_a001_"+key
            jobs.append(dict(id=jobid,attempt=ATTEMPT,resource=resource,priority=priority,env=env,cwd=str(src),
                             hash_manifest=str(manifest),resume_safe=True,needs_states=deps,outputs=list(map(str,products)),commands=[args]))
            return jobid
        parents={p:obj(Path(p)/"input_manifest.json")["files"] for p in {r["parent"] for r in rows}}
        inputs_by_source={}
        for r in rows:
            source=Path(r["source"])
            if str(source) not in inputs_by_source:
                inputs_by_source[str(source)]={str(p):parents[r["parent"]][str(p)] for d in ("src","scripts")
                                              for p in (source/d).rglob("*.py") if str(p) in parents[r["parent"]]}
                assert str(source/"scripts/score_dataset_standard.py") in inputs_by_source[str(source)]
        shared_replay=inputs_by_source[str(PARENTS/"market/a001/source")]
        pre=add("preflight","preflight",None,{**common,**shared_replay},[],[OUT/"preflight.json"],40,"cpu")
        complete=[]
        for index,r in enumerate(rows):
            lock=lock_check(r)
            run=Path(r["run"])
            inputs={**common,**inputs_by_source[r["source"]]}
            paths=[Path(r["lock"]),Path(r["val"]),run/"training_state.pt",run/"config.yaml",run/"preprocessing.json",run/"distribution.json"]
            paths.extend(run/f"epoch_{e}.pt" for e in range(1,9))
            inputs.update({str(p):sha(p) for p in paths})
            key=f"{r['arm'].lower()}_{r['seed']}"
            p=Path(r["scores"])
            if r["arm"]!="A":
                dep=add("score","score_"+key,r,inputs,[pre],[p,p.with_suffix(".json")],45+index,"gpu")
            else:
                dep=pre
                inputs.update({str(q):sha(q) for q in (p,p.with_suffix(".json"))})
            complete.append(add("replay","replay_"+key,r,{**inputs,**shared_replay},[dep],
                                [folder(r)/"weekly.parquet",folder(r)/"replay.json"],80+index,"cpu"))
        add("report","report",None,{**common,**shared_replay},complete,[OUT/"complete.json",OUT/"weekly.parquet",OUT/"metrics.csv"],110,"cpu")
        worker.validate_jobs(worker.original.scan_jobs(WORKER)+jobs)
        save(jobs_path,jobs)
    for job in obj(jobs_path):
        worker.publish_job(WORKER,job)
    print("Published",len(obj(jobs_path)),"durable jobs for",len(obj(OUT/"inventory.json")["rows"]),"locked runs",flush=True)


def publish_report_fix():
    """Supersede only the unstarted a001 report; all compute jobs retain their signed source."""
    import durable_research_worker as worker
    batch=OUT.parent/"a002_report"
    original=next(j for j in obj(OUT/"jobs.json") if j["id"]=="p6hist_local_a001_report")
    new_id="p6hist_local_a002_report"
    prior=worker.original.read_state(WORKER,original["id"])
    assert prior is None or (prior.get("state")=="BLOCKED" and prior.get("superseded_by")==new_id)
    if not (batch/"jobs.json").exists():
        src=batch/"source"
        src.mkdir(parents=True,exist_ok=True)
        runner=src/Path(__file__).name
        shutil.copy2(__file__,runner)
        manifest=obj(original["hash_manifest"])
        manifest["files"][str(runner)]=sha(runner)
        save(batch/"manifest.json",manifest)
        job=dict(original,id=new_id,attempt="p6-local-history-a002-report",cwd=str(src),
                 hash_manifest=str(batch/"manifest.json"),commands=[[sys.executable,"-B","-u",str(runner),"report"]])
        save(batch/"jobs.json",[job])
        save(batch/"revision.json",dict(supersedes=original["id"],reason="Avoid double passing weeks already returned by original parent metrics.",
             scope="Report serialization only; all score, ledger, lock, output paths and definitions unchanged."))
    worker.publish_job(WORKER,obj(batch/"jobs.json")[0])
    if prior is None:
        worker.set_state(WORKER,original,"BLOCKED",reason="superseded before start: duplicate weeks argument at report aggregation",
                         superseded_by=new_id)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("publish","publish-report-fix","preflight","score","replay","report"))
    p.add_argument("arm",nargs="?")
    p.add_argument("seed",nargs="?",type=int)
    a=p.parse_args()
    if a.stage=="publish":
        publish()
    elif a.stage=="publish-report-fix":
        publish_report_fix()
    elif a.stage=="preflight":
        cache()
    elif a.stage=="report":
        report()
    else:
        row=next(r for r in obj(OUT/"inventory.json")["rows"] if (r["arm"],r["seed"])==(a.arm,a.seed))
        (score if a.stage=="score" else replay_member)(row)
