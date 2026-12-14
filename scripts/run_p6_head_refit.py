"""Refit the original scalar reranker and native BCE on each frozen new P6 backbone."""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(os.environ.get("QUANT_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
OUT=ROOT/"outputs/p6_head_refit_v1/attempts/a001"
SOURCE=OUT/"source"
PARENT=ROOT/"outputs/p6_inputs_v1/attempts/a004"
ORIGINAL=ROOT/"outputs/p6_muon_linear_seeds_v1"
NATIVE=ROOT/"outputs/p6_linear_native_bce443_v1"
STANDARD=ROOT/"outputs/dataset_v2/standard_v1/snapshots"
PROTOCOL=ROOT/"docs/research_20261203_p6_head_refit_protocol.md"
PYTHON=ROOT/"outputs/pretrained_longshort_v1/venv/Scripts/python.exe"
ARMS=("M30","SECTOR","RELATIVE","BETA")
SEEDS=(42,43,44,45,46)
ENCODERS=(42,43,44)


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def sha(path):
    import hashlib
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)


def family_dir(arm):
    return OUT/"families"/arm


def specs(arm):
    if arm=="BASE":
        return {s:dict(arm=arm,seed=s,run=str(ROOT/f"outputs/p6_muon_seeds_v1/seed{s}/runs/research_P6_MUON_SQRELU_F0_s{s}_a1"),
                 validation_scores=str(ROOT/f"outputs/p6_muon_seeds_v1/seed{s}/scores/P6_MUON_SQRELU/validation.parquet"),
                 test_scores=str(ROOT/f"outputs/p6_muon_seeds_v1/seed{s}/scores/P6_MUON_SQRELU/test.parquet"),
                 lock=str(ROOT/f"outputs/p6_muon_seeds_v1/seed{s}/selections/P6_MUON_SQRELU/lock.json")) for s in SEEDS}
    return {s:dict(arm=arm,seed=s,run=str(PARENT/f"members/{arm}_s{s}/run"),
                   validation_scores=str(PARENT/f"members/{arm}_s{s}/validation.parquet"),
                   test_scores=str(PARENT/f"members/{arm}_s{s}/test.parquet"),
                   lock=str(PARENT/f"members/{arm}_s{s}/selection/lock.json")) for s in SEEDS}


def phases():
    original=read(ROOT/"outputs/bce_old_roster_vectors_v1/dates.json")
    coverage=pd.read_csv(ROOT/"outputs/p6_linear_native_bce_v1/training_coverage_20261123.csv",parse_dates=["date"])
    np.testing.assert_array_equal(coverage.date,pd.DatetimeIndex(original["train"]))
    train=pd.DatetimeIndex(coverage.loc[coverage.available_stocks.gt(0),"date"])
    import weekly_policy_study as study
    result=dict(train=train,validation=study.calendar("validation").index,test=study.calendar("test").index)
    assert (len(train),len(result["validation"]),len(result["test"]))==(443,153,295)
    return result


def backend(arm):
    sys.path[:0]=[str(SOURCE/"src"),str(SOURCE/"scripts")]
    import quant_mvp.financial_return as financial
    assert Path(financial.__file__).resolve().is_relative_to(SOURCE)
    import run_pseries_linear_seeds as p
    import run_p6_linear_native_bce as n
    assert Path(p.__file__).resolve().is_relative_to(SOURCE)
    p.OUT=OUT;p.SRC=SOURCE;p.q.OUT=OUT;p.q.SRC=SOURCE
    p.q.TRAIN=PARENT/"data/train"
    p.q.STANDARD=STANDARD if arm=="BASE" else PARENT/"data"
    p.source=execution_source
    n.OUT=family_dir(arm);n.phases=phases;n.specs=lambda:specs(arm)
    return p,n


def verify():
    for path,digest in read(OUT/"input_manifest.json")["files"].items():
        assert sha(path)==digest,path
    expected=read(OUT/"input_manifest.json")["eligibility_files"]
    assert expected==sorted(str(p.resolve()) for p in (ROOT/"data/margin_eligibility").glob("*Q*.json"))
    for arm in ("BASE",*ARMS):
        assert read(family_dir(arm)/"input_manifest.json")["parent_sha"]==sha(OUT/"input_manifest.json")


def execution_source(spec,phase):
    import run_pseries_linear_seeds as p
    folder=STANDARD/("validation" if phase=="validation" else "history")
    frame,schedule,_=p.linear.tail.phase_proxy(folder,p.linear.tail.snapshot(folder),p.q.TAPE,
                                              p.q.TAPE.with_name("eligibility.parquet"),phase=phase)
    raw=pd.read_parquet(spec["validation_scores" if phase=="validation" else "test_scores"])
    raw.date=pd.to_datetime(raw.date)
    lock=read(spec["lock"])
    scores=[p.scalar_pair(raw,lock[side+"_epochs"]) for side in ("long","short")]
    raw_frame=p.linear.tail.score_pair(frame,*scores,schedule)
    return p.linear.tail.attach_features(p.normalize(raw_frame),folder/"weekly.parquet",p.linear.FEATURES),schedule,raw_frame


def load_heads(arm,seed,new=True):
    p,_=backend(arm)
    folder=OUT/arm/f"seed{seed}" if new else ORIGINAL/"P6_MUON_SQRELU"/f"seed{seed}"
    lock=read(folder/"validation_lock.json")
    assert lock["heads_sha256"]==sha(folder/"heads.pt")
    states=torch.load(folder/"heads.pt",weights_only=True,map_location="cpu")
    result={}
    for side,saved in states.items():
        net=p.linear.tail.model_for("linear",33);net.load_state_dict(saved["state"])
        result[side]=(net.eval(),saved["center"].numpy(),saved["scale"].numpy())
    return result


def prepare():
    import importlib.metadata
    assert PROTOCOL.exists() and not OUT.exists()
    OUT.mkdir(parents=True)
    shutil.copytree(PARENT/"source",SOURCE,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name in ("run_p6_head_refit.py","p6_head_refit_bce.py","report_p6_head_refit.py"):
        shutil.copy2(ROOT/"scripts"/name,SOURCE/"scripts"/name)
    files=[PROTOCOL,PARENT/"input_manifest.json",PARENT/"prepared.json",PARENT/"report/complete.json",
           PARENT/"report/audit.json",NATIVE/"validation_lock.json",NATIVE/"prepared_inputs.json",
           NATIVE/"signals.csv",NATIVE/"complete.json",
           ROOT/"outputs/bce_old_roster_vectors_v1/dates.json",
           ROOT/"outputs/p6_linear_native_bce_v1/training_coverage_20261123.csv",
           ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",
           ROOT/"outputs/tail_rerank_v1/oof_source.parquet",
           ROOT/"outputs/rank_risk_v1/a005/complete.json"]
    for name,h in read(PARENT/"report/complete.json")["files"].items():
        path=PARENT/"report"/name;assert sha(path)==h;files.append(path)
    for phase in ("validation","test"):
        files.extend(ORIGINAL/f"orders/{phase}/P6_MUON_SQRELU_linear/{book}.parquet" for book in ("L20","S10"))
    files+=list(SOURCE.rglob("*.py"))
    for path,h in read(PARENT/"input_manifest.json")["files"].items():
        assert sha(path)==h;files.append(Path(path))
    for path,h in read(PARENT/"prepared.json")["files"].items():
        assert sha(path)==h;files.append(Path(path))
    parents={}
    for arm in ("BASE",*ARMS):
        for s in specs(arm).values():
            run=Path(s["run"])
            paths=[Path(s[k]) for k in ("lock","validation_scores","test_scores")]
            paths += [run/k for k in ("config.yaml","preprocessing.json","training_state.pt")]
            paths += [run/f"epoch_{e}.pt" for e in range(1,9)]
            files+=paths
            parents.update({str(p):sha(p) for p in paths})
    for seed in SEEDS:
        directory=ORIGINAL/"P6_MUON_SQRELU"/f"seed{seed}"
        files.extend(directory/f for f in ("heads.pt","validation_lock.json"))
    for seed in ENCODERS:
        files.extend([NATIVE/f"native_fixed5_s{seed}.pt",NATIVE/f"native_s{seed}_data.npz",
                      ROOT/"outputs/directional_2018"/("features.npz" if seed==42 else f"features_s{seed}.npz")])
    eligibility=sorted((ROOT/"data/margin_eligibility").glob("*Q*.json"));files+=eligibility
    write(OUT/"input_manifest.json",dict(files={str(p.resolve()):sha(p) for p in sorted(set(files))},
          eligibility_files=sorted(str(p.resolve()) for p in eligibility),arms=ARMS,seeds=SEEDS,
          python=sys.version,versions={p:importlib.metadata.version(p) for p in ("numpy","pandas","torch","pyarrow","scikit-learn")}))
    write(OUT/"parents_manifest.json",dict(files=parents))
    for arm in ("BASE",*ARMS):
        write(family_dir(arm)/"input_manifest.json",dict(parent_sha=sha(OUT/"input_manifest.json"),
                                                     eligibility_files=sorted(str(p.resolve()) for p in eligibility)))
    write(OUT/"dates.json",{k:v.astype(str).tolist() for k,v in phases().items()})
    print(OUT,flush=True)


def preflight(cuda=False):
    verify()
    from p6_head_refit_bce import smoke
    if not cuda:
        smoke()
    checks=[]
    for arm in ARMS:
        p,_=backend(arm)
        for year in (2010,2014):
            cfg=p.prefix_config(specs(arm)[42],year)
            data=p.arrays(cfg)
            anchors=p.training_anchors(cfg,data[2],data[4])
            assert len(anchors) and anchors.max()+5<cfg["train_end"]
            assert cfg["market_features"]==37 and cfg["fit_cutoff"].startswith(str(year))
            if cuda:
                from quant_mvp.financial_return import date_mean_nll,within_group_pair_loss
                from quant_mvp.overnight_variants import build_optimizer
                torch.manual_seed(42)
                net=p.build_model(cfg,data[8],data[9]).cuda().train()
                ts=anchors[-1:];batch=p.make_batch(data,ts,cfg,torch.device("cuda"))
                target=torch.from_numpy(data[1][ts]).cuda()
                mask=torch.from_numpy(data[2][ts]&data[4][ts]).cuda()
                z=net(*batch)
                loss=date_mean_nll(z,target,mask,net.family,mean_s_ref=net.s_ref)+.1*within_group_pair_loss(z,target,mask,net.s_ref)
                loss.backward()
                assert torch.isfinite(loss) and all(torch.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None)
                opt=build_optimizer(net,[dict(params=list(net.parameters()))],cfg);opt.step()
                del net,opt,batch,z;torch.cuda.empty_cache()
            checks.append(dict(arm=arm,cutoff=year,anchors=len(anchors)))
            del data
    write(OUT/("preflight_cuda.json" if cuda else "preflight_cpu.json"),dict(pass_all=True,checks=checks))


def prefix(arm,seed):
    verify();p,_=backend(arm)
    p.prepare_oof(arm,seed,specs(arm)[seed])
    files=[OUT/arm/f"seed{seed}"/f"oof_{year}.parquet" for year in (2010,2014)]
    files.append(OUT/arm/f"seed{seed}/oof_source.parquet")
    write(OUT/f"prefix_{arm}_{seed}.json",dict(files={str(f):sha(f) for f in files},epochs=8,cutoffs=[2010,2014]))


def linear(arm,seed):
    verify();p,_=backend(arm)
    p.fit(arm,seed,specs(arm)[seed])
    write(OUT/f"linear_{arm}_{seed}.json",dict(lock=sha(OUT/arm/f"seed{seed}/validation_lock.json")))


def cache(arm,history=False):
    verify();_,n=backend(arm)
    if history:
        verify_locks()
        for seed in ENCODERS:n.export_cache(seed,"test")
    else:
        if arm!="BASE":
            for seed in SEEDS:n.export_cache(seed,"train")
        for seed in ENCODERS:n.export_cache(seed,"validation")
    write(OUT/(f"history_cache_{arm}.json" if history else f"cache_{arm}.json"),dict(complete=True))


def lock_all():
    verify()
    linear={f"{a}/{s}":sha(OUT/a/f"seed{s}/validation_lock.json") for a in ARMS for s in SEEDS}
    bce={a:sha(family_dir(a)/"bce_lock.json") for a in ARMS}
    write(OUT/"all_validation_locks.json",dict(linear=linear,bce=bce))


def verify_locks():
    locks=read(OUT/"all_validation_locks.json")
    for key,h in locks["linear"].items():
        a,s=key.split("/");assert sha(OUT/a/f"seed{s}/validation_lock.json")==h
    for a,h in locks["bce"].items():assert sha(family_dir(a)/"bce_lock.json")==h


def publish():
    import durable_research_worker as worker
    central=ROOT/"outputs/research_worker_v1";jobs=[]
    def add(stage,resource,products,needs):
        job=dict(id=f"p6_head_refit_a001_{stage}",attempt="p6-head-refit-a001",priority=68 if resource=="cpu" else 280,
                 resource=resource,cwd=str(SOURCE),hash_manifest=str(OUT/"input_manifest.json"),resume_safe=True,max_command_restarts=3,
                 commands=[[str(PYTHON),"-B","-u",str(SOURCE/"scripts/run_p6_head_refit.py"),stage]],
                 outputs=[str(OUT/p) for p in products],needs_states=needs,
                 env=dict(QUANT_PROJECT_ROOT=str(ROOT),PYTHONPATH=os.pathsep.join([str(SOURCE/"src"),str(SOURCE/"scripts")]),
                          PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        jobs.append(job);return job["id"]
    cpu=add("preflight_cpu","cpu",["preflight_cpu.json"],["p6_inputs_a004_report"])
    gpu=add("preflight_cuda","gpu",["preflight_cuda.json"],[cpu])
    ready=[]
    for arm in ARMS:
        linear_jobs=[]
        for seed in SEEDS:
            pf=add(f"prefix_{arm}_{seed}","gpu",[f"prefix_{arm}_{seed}.json"],[gpu])
            linear_jobs.append(add(f"linear_{arm}_{seed}","cpu",[f"linear_{arm}_{seed}.json"],[pf]))
        encoded=add(f"cache_{arm}","gpu",[f"cache_{arm}.json"],[gpu])
        built=add(f"baskets_{arm}","cpu",[f"families/{arm}/baskets_complete.json"],[encoded,*linear_jobs])
        ready.append(add(f"bce_{arm}","cpu",[f"families/{arm}/bce_lock.json"],[built]))
    base_cache=add("cache_BASE","gpu",["cache_BASE.json"],[gpu])
    base_inputs=add("baskets_BASE","cpu",["families/BASE/baskets_complete.json"],[base_cache])
    all_locked=add("locks","cpu",["all_validation_locks.json"],ready)
    historical=[add(f"history_cache_{a}","gpu",[f"history_cache_{a}.json"],[all_locked]) for a in ARMS]
    add("report","cpu",["report/complete.json","report/audit.json","report/validation_metrics.csv","report/test_metrics.csv"],
        [all_locked,base_inputs,*historical])
    worker.validate_jobs(worker.original.scan_jobs(central)+jobs)
    write(OUT/"jobs.json",jobs)
    for j in jobs:worker.publish_job(central,j)
    print(len(jobs),"jobs published",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    stage=sys.argv[1]
    if stage=="prepare":prepare()
    elif stage=="publish":publish()
    elif stage=="preflight_cpu":preflight()
    elif stage=="preflight_cuda":preflight(True)
    elif stage=="locks":lock_all()
    elif stage=="report":
        verify();verify_locks()
        from report_p6_head_refit import report
        report()
    elif stage.startswith("history_cache_"):cache(stage.removeprefix("history_cache_"),True)
    elif stage.startswith("prefix_") or stage.startswith("linear_"):
        kind,arm,seed=stage.split("_");(prefix if kind=="prefix" else linear)(arm,int(seed))
    elif stage.startswith("cache_"):cache(stage.removeprefix("cache_"))
    elif stage.startswith("baskets_"):
        from p6_head_refit_bce import build_inputs
        verify();build_inputs(stage.removeprefix("baskets_"))
    elif stage.startswith("bce_"):
        from p6_head_refit_bce import train
        verify();train(stage.removeprefix("bce_"))
    else:raise ValueError(stage)
