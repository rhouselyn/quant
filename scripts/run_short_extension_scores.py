"""Replay the two locked short portfolios over four more matured decisions."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import audit_pure_short_extension as extension
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/weekly_extension_v1/a001"
SNAP=DATA/"snapshot"
PARENT=ROOT/"outputs/pure_short_extension_v1/a001"
M6=ROOT/"outputs/m6_history_v1"
DYT=ROOT/"outputs/dyt_cs_followup_v1"
RECOVERY=ROOT/"outputs/m6_member_recovery_v1/a001"
CAL=ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet"
START=pd.Timestamp("2026-10-09");FINAL=pd.Timestamp("2026-11-20")
BRIDGE=pd.to_datetime(["2026-10-09","2026-10-16","2026-10-23"])
EXTRA=pd.to_datetime(["2026-10-30","2026-11-06","2026-11-13","2026-11-20"])
ARMS=("S","S_CASH80")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def specs():
    m={f"M{s['seed']}":s for s in read(M6/"catalog_2.json")["members"] if s["arm"]=="M6FROZEN"}
    m["D44"]=next(s for s in read(DYT/"specs.json") if s["arm"]=="DYT_SELF" and s["seed"]==44)
    assert set(m)=={"M42","M43","M44","D44"}
    return m


def library(tag):
    return DYT/"frozen_source" if tag=="D44" else M6/"source/f4ee7fd25745fbe5"


def activate(tag):
    source=library(tag)
    sys.path[:0]=[str(source/"scripts"),str(source/"src")]
    os.chdir(ROOT)


def checkpoint(tag,s,epoch):
    run=Path(s["run"])
    if tag in ("M43","M44"):run=RECOVERY/"runs"/run.name
    return run/f"epoch_{epoch}.pt"


def preflight():
    assert read(DATA/"complete.json")["snapshot"]==sha(SNAP/"manifest.json")
    check=read(PARENT/"complete.json")
    for n in ("weeks.parquet","events.parquet"):assert check["files"][n]==sha(PARENT/n)
    assert {a["week"] for a in read(DATA/"complete.json")["anchors"]}=={d.date().isoformat() for d in EXTRA}
    digest={}
    for tag,s in specs().items():
        lock=read(Path(s["lock"]));run=Path(s["run"])
        assert sha(run/"config.yaml")==lock["config_sha256"] and sha(run/"preprocessing.json")==lock["preprocessing_sha256"]
        original=Path(s["test_scores"]);meta=read(original.with_suffix(".json"))
        assert meta["scores_sha256"]==sha(original) and meta["lock_sha256"]==sha(Path(s["lock"]))
        assert meta["config_sha256"]==lock["config_sha256"] and meta["preprocessing_sha256"]==lock["preprocessing_sha256"]
        for e in lock["short_epochs"]:
            p=checkpoint(tag,s,e);h=sha(p)
            assert h==lock["checkpoint_sha256"][str(e)]==meta["checkpoint_sha256"][str(e)]
            if tag in ("M43","M44"):assert read(RECOVERY/"complete.json")["weights"][str(p)]==h
        digest[tag]=sha(Path(s["lock"]))
    dump("ready.json",dict(source_snapshot=sha(SNAP/"manifest.json"),locks=digest,reference=sha(PARENT/"complete.json")))


def score(tag):
    activate(tag)
    import score_dataset_standard as orig
    s=specs()[tag];run=Path(s["run"]);lock=read(Path(s["lock"]));cfg=yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    pre=read(run/"preprocessing.json")
    if tag=="D44":
        orig.financial_run_identity(run,cfg,pre)
        assert orig.members(run,cfg,Path(s["lock"]))==lock["epochs"]
    else:
        assert orig.distribution_metadata(cfg,pre)==read(run/"distribution.json")
    cfg=dict(cfg,cache_path=str(SNAP/"weekly.parquet"),market_path=str(SNAP/"market_features.csv"),
             universe_path=str(SNAP/"universe.csv"),scores_only=True,frozen_preprocessing=pre)
    assert not cfg.get("industry_ids_path")
    torch.set_num_threads(2);data=orig.arrays(cfg);days=pd.DatetimeIndex(data[6])
    a,b=days.searchsorted(START),days.searchsorted(FINAL,side="right")
    np.testing.assert_array_equal(days[a:b],BRIDGE.union(EXTRA))
    model=orig.build_model(cfg,data[8],data[9]).cpu().eval();parts=[]
    for epoch in lock["short_epochs"]:
        checkpoint_path=checkpoint(tag,s,epoch)
        assert sha(checkpoint_path)==lock["checkpoint_sha256"][str(epoch)]
        model.load_state_dict(torch.load(checkpoint_path,map_location="cpu",weights_only=True))
        p=orig.predict(model,data,cfg,a,b,torch.device("cpu"))
        parts.append(p[orig.score_columns(p)].assign(epoch=epoch))
    f=pd.concat(parts,ignore_index=True);f["date"]=pd.to_datetime(f.date)
    old=pd.read_parquet(s["test_scores"]);old["date"]=pd.to_datetime(old.date)
    key=["date","symbol","epoch"]
    x=f[f.date.isin(BRIDGE)].set_index(key).sort_index()
    y=old[old.date.isin(BRIDGE)&old.epoch.isin(lock["short_epochs"])].set_index(key).sort_index()
    assert x.index.equals(y.index) and x.available.equals(y.available)
    np.testing.assert_allclose(x.score,y.score,atol=2e-5,rtol=1e-4,equal_nan=True)
    dest=OUT/(tag+".parquet");save(dest,lambda p:f.to_parquet(p,index=False))
    dump(tag+".json",dict(weeks=len(days[a:b]),epochs=lock["short_epochs"],bridge_rows=len(x),
                          max_score_error=float((x.score-y.score).abs().max()),score=sha(dest)))


def execution():
    activate("M42")
    import build_dataset_replay_inputs as raw
    import evaluate_dataset_three_year as ev
    cutoff=pd.Timestamp("2026-12-01")
    keys=pd.read_parquet(SNAP/"weekly.parquet",columns=["date","symbol"],filters=[("date",">=",START)])
    elig=raw.eligibility(keys,raw.read_short_snapshots(cutoff))
    ep=OUT/"eligibility.parquet";save(ep,lambda p:elig.to_parquet(p,index=False))
    cols=["date","symbol","open","close"];filters=[("date",">=",pd.Timestamp("2025-10-01"))]
    rt=pd.read_parquet(DATA/"raw.parquet",columns=[*cols,"volume"],filters=filters)
    hf=pd.read_parquet(DATA/"hfq.parquet",columns=cols,filters=filters)
    market=pd.DatetimeIndex(pd.read_parquet(CAL,columns=["trade_date"]).trade_date)
    tape=raw.execution_tape(rt,hf,market,cutoff);tp=OUT/"open.parquet"
    save(tp,lambda p:tape[tape.date>=START].to_parquet(p,index=False))
    ev.TEST_START=START
    frame,schedule,_=ev.phase_proxy(SNAP,read(SNAP/"manifest.json"),tp,ep,phase="test")
    np.testing.assert_array_equal(schedule.date,BRIDGE.union(EXTRA))
    old=pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet",filters=[("date","in",BRIDGE.tolist())])
    check=["amount","short_ok","long_r","short_r","long_entry","short_entry","exit_at","entry_at","borrow_days"]
    idx=["date","symbol"];a=old.set_index(idx)[check].sort_index();b=frame[frame.date.isin(BRIDGE)].set_index(idx)[check].sort_index()
    pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=0)
    fp=OUT/"execution.parquet";save(fp,lambda p:frame.to_parquet(p,index=False))
    dump("execution.json",dict(bridge_rows=len(a),frame=sha(fp),opening=sha(tp),eligibility=sha(ep)))


def evaluate():
    activate("M42")
    import rank_risk_parent as parent
    from quant_mvp.financial_scoring import fuse_probability_epochs,fuse_probability_seeds
    frame=pd.read_parquet(OUT/"execution.parquet");assert sha(OUT/"execution.parquet")==read(OUT/"execution.json")["frame"]
    key=["date","symbol"];m6=[];dyt=None
    for tag,s in specs().items():
        p=OUT/(tag+".parquet");assert sha(p)==read(OUT/(tag+".json"))["score"]
        v=pd.read_parquet(p);epochs=read(Path(s["lock"]))["short_epochs"]
        if tag=="D44":
            parts=[v[v.epoch==e].set_index(key).sort_index() for e in epochs]
            for z in parts[1:]:assert z.index.equals(parts[0].index) and z.available.equals(parts[0].available)
            dyt=pd.Series(np.mean([z.score.to_numpy() for z in parts],axis=0),index=parts[0].index,name="score_short")
        else:m6.append(fuse_probability_epochs(v,epochs,Path(s["run"]).name))
    ms=fuse_probability_seeds(m6).set_index(key).score.rename("score_short")
    def roster(scores):
        f=frame.set_index(key)[["amount","short_ok"]].join(scores).reset_index();f["score_long"]=f.score_short
        return {d:[n for _,n in parent.pick_targets(g,0,10,0.,1.)] for d,g in f.groupby("date")}
    primary,other=roster(ms),roster(dyt)
    historic=pd.read_parquet(PARENT/"events.parquet");oldweeks=pd.read_parquet(PARENT/"weeks.parquet")
    dates=pd.DatetimeIndex(oldweeks.date.unique()).sort_values().union(EXTRA)
    plans={a:{d:{} for d in dates} for a in ARMS}
    for (a,d),g in historic.groupby(["arm","date"]):
        assert g.symbol.is_unique
        plans[a][d]={(-1,n):float(v) for n,v in zip(g.symbol,g.desired)}
    last=set();log=[]
    for d in BRIDGE.union(EXTRA):
        m,v=primary[d],other[d];blend=extension.blend.merge(m,v,last,10,"STICKY")
        proposed={"S":{(-1,n):.1 for n in m},"S_CASH80":{(-1,n):.8*w for n,w in blend.items()}}
        for arm,targets in proposed.items():
            if d in BRIDGE and (arm=="S" or d>BRIDGE[0]):
                ref=plans[arm][d];assert set(ref)==set(targets),(arm,d)
                np.testing.assert_allclose([ref[k] for k in targets],list(targets.values()),atol=1e-12,rtol=0)
            if d in EXTRA:plans[arm][d]=targets
        log.extend(dict(date=d,symbol=n,m6=n in m,dyt=n in v,sticky=n in last) for n in sorted(set(m)|set(v)))
        last=set(m)|set(v)
    prev=pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet")
    prev=prev[prev.date.isin(dates.difference(EXTRA))]
    combined=pd.concat([prev,frame[frame.date.isin(EXTRA)]],ignore_index=True)
    schedule=combined[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(schedule.date,dates);np.testing.assert_array_equal(schedule.exit_at.iloc[:-1],schedule.entry_at.iloc[1:])
    allw=[];alle=[];err=0.
    for a in ARMS:
        w,e=study.ledger(OUT,"test",a,combined,schedule,plans[a]);allw.append(w);alle.append(e)
        for fee,g in w.groupby("fee"):
            base=oldweeks[(oldweeks.arm==a)&(oldweeks.fee==fee)].set_index("date")
            got=g.set_index("date").loc[base.index,extension.MEASURES]
            np.testing.assert_allclose(got,base[extension.MEASURES],atol=1e-12,rtol=0)
            state={}
            for row in g.itertuples():
                net,state=extension.independent(e[e.date.eq(row.date)],fee,row,state)
                err=max(err,abs(net-row.net));assert abs(net-row.net)<1e-12
    w=pd.concat(allw);new=w[w.date.isin(EXTRA)]
    for n,g in (("weeks",w),("events",pd.concat(alle)),("members",pd.DataFrame(log))):
        save(OUT/(n+".parquet"),lambda p:g.to_parquet(p,index=False))
    save(OUT/"four_weeks.csv",lambda p:new.to_csv(p,index=False))
    comp=new.groupby(["arm","fee"]).net.agg(lambda r:(1+r).prod()-1).rename("compound").reset_index()
    save(OUT/"compounded.csv",lambda p:comp.to_csv(p,index=False))
    dump("complete.json",dict(weeks=len(dates),prefix=297,new=4,weekly_rows=len(w),max_abs_error=err,
                              files={n:sha(OUT/n) for n in ("weeks.parquet","events.parquet","members.parquet","four_weeks.csv","compounded.csv")}))


def publish(attempt):
    src=PARENT/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[DATA/"manifest.json",RECOVERY/"manifest.json",PARENT/"complete.json",PARENT/"weeks.parquet",PARENT/"events.parquet",M6/"catalog_2.json",DYT/"specs.json",CAL]
    for directory in (ROOT/"data/margin_eligibility",ROOT/"data/margin_eligibility_sse_short"):
        files.extend(directory.glob("*Q*.json"))
    for source in {library("D44"),library("M42")}:
        for field in ("scripts","src"):files.extend((source/field).rglob("*.py"))
    for tag,s in specs().items():
        run=Path(s["run"]);lock=Path(s["lock"])
        files.extend([lock,Path(s["test_scores"]),Path(s["test_scores"]).with_suffix(".json"),
                      *(run/n for n in ("config.yaml","preprocessing.json","distribution.json"))])
        if tag in ("M42","D44"):files.extend(run/f"epoch_{e}.pt" for e in read(lock)["epochs"])
        if tag=="D44":files.append(run/"training_state.pt")
    deps.append(ROOT/"docs/research_20261203_short_extension_scores_recovery_a002.md")
    stages={"preflight":["ready.json"],**{s:[s+".parquet",s+".json"] for s in specs()},"execution":["execution.json","execution.parquet"],
            "history":["complete.json","four_weeks.csv","compounded.csv"]}
    study.publish("short_extension_scores",attempt,Path(__file__),ROOT/"docs/research_20261203_short_extension_scores_protocol.md",
                  deps,files,stages,prerequisite=["weekly_extension_a001_verify","m6_member_recovery_a001_verify"])


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="publish":publish(sys.argv[2])
    elif stage in ("M42","M43","M44","D44"):score(stage)
    else:{"preflight":preflight,"execution":execution,"history":evaluate}[stage]()
