"""Merge a validated ensemble and an independently ranked single seed on each side."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import run_offshore_equity as offshore
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DYT=ROOT/"outputs/dyt_cs_followup_v1"
P6=ROOT/"outputs/p6_muon_linear_seeds_v1"
MONTH=ROOT/"outputs/offshore_equity_v1/a001"
KINDS=("AVG","STICKY")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def merge(first,second,last,cap,kind):
    names=sorted(set(first)|set(second))
    original=np.array([(int(s in first)+int(s in second))/(2*cap) for s in names])
    w=original.copy()
    if kind=="STICKY" and names:
        w*=np.array([1+int(s in last) for s in names])
        w*=original.sum()/w.sum()
    return dict(zip(names,w))


def preflight():
    a=merge(["X","Y"],["Y","Z"],{"X"},2,"STICKY")
    np.testing.assert_allclose([a[k] for k in ("X","Y","Z")],[.4,.4,.2])
    assert merge([],[],set(),10,"AVG")=={}
    np.testing.assert_allclose(sum(merge(["X"],[],set(),10,"STICKY").values()),.05)
    dump("fit.json",dict(frozen_month=sha(MONTH/"fit.json"),short_lock=sha(DYT/"selections/DYT_SELF_s44/lock.json")))


def alternatives(phase,frame,dates,needed):
    import rank_risk_parent as parent
    result={}
    if "L" in needed:
        ranks=pd.read_parquet(study.ORDERS/phase/study.TAG/"ranks.parquet",columns=["date","symbol","rank_46"],
                              filters=[("side","=","long"),("long_n","=",0)])
        for d,g in ranks[ranks.date.isin(dates)].groupby("date"):
            result[d,"L"]=g.sort_values(["rank_46","symbol"]).symbol.iloc[:20].tolist()
    if "S" in needed:
        source=DYT/"scores/DYT_SELF_s44"
        lock=json.loads((DYT/"selections/DYT_SELF_s44/lock.json").read_text(encoding="utf8"))
        epochs=lock["short_epochs"]
        r=pd.read_parquet(source/(phase+".parquet"),columns=[*prior.KEY,"score","available","epoch"],filters=[("epoch","in",epochs)])
        r["date"]=pd.to_datetime(r.date,errors="raise")
        aligned=[r[r.epoch==e].set_index(prior.KEY).sort_index() for e in epochs]
        for v in aligned[1:]:
            assert v.index.equals(aligned[0].index) and v.available.equals(aligned[0].available)
        score=pd.Series(np.mean([v.score.to_numpy() for v in aligned],axis=0),index=aligned[0].index)
        f=frame.set_index(prior.KEY)[["amount","short_ok"]].join(score.rename("score_short")).reset_index()
        assert f.groupby("date").score_short.count().gt(0).all()
        f["score_long"]=f.score_short
        for d,g in f.groupby("date"):
            result[d,"S"]=[s for _,s in parent.pick_targets(g,0,10,0.,1.)]
    return result


def parent_check(phase,leg,ledger):
    root,arm,seed,book=(P6,"P6_MUON_SQRELU_linear",46,"L20") if leg=="L" else (DYT,"DYT_SELF",44,"S10")
    src=pd.read_parquet(root/"report/weekly.parquet",filters=[("phase","=",phase),("book","=",book),("arm","=",arm),
                        ("seed","=",seed),("ensemble","=",False)])
    cols=["net","turnover","gross_ret","trading_cost","borrow_cost","long_w","short_w"]
    ref=src.rename(columns={"trade_bps":"fee"}).set_index(["date","fee"])[cols]
    own=ledger.set_index(["date","fee"])[cols]
    pd.testing.assert_frame_equal(own,ref.loc[own.index],check_dtype=False,rtol=0,atol=1e-12)


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*KINDS,*[s+k for s in ("L","S") for k in ("","_SEED","_AVG","_STICKY")]]
    if phase=="test":
        arms=study.phase_arms(OUT,phase,KINDS)
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for s,k in lock["sides"].items():arms.extend([s,s+"_SEED",k])
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    routed=any(a in KINDS for a in arms)
    needed={s for s in ("L","S") if routed or s in arms}
    alt=alternatives(phase,frame,signal.index,needed)
    orders={a:{} for a in arms}
    previous={"L":set(),"S":set()}
    if routed:
        f=json.loads((MONTH/"fit.json").read_text())["models"]["OFF"]
        market=offshore.predict(f,offshore.aligned(signal.index,offshore.monthly()))
        parent=json.loads((offshore.PARENT/"fit.json").read_text())
        q=parent["heads"]["PROB"]["prior"]
        slopes=np.average(parent["slopes"],axis=0,weights=[1-q,q])
        ranks=prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),signal.index)
        prem=pd.Series(ranks.to_numpy()@slopes,index=ranks.index)
        priced=set(ranks.index.get_level_values(0).unique())
    days=frame.groupby("date").borrow_days.first()
    records=[]
    for i,(day,z) in enumerate(signal.items()):
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sign,s):1/cap for s in p6.get((day,side),[])[:cap]}
        value={}; targets={}
        for s in sorted(needed):
            side,sgn,cap=("long",1,20) if s=="L" else ("short",-1,10)
            base,other=experts[day,side],alt[day,s]
            candidates={"":{n:1/cap for n in base},"_SEED":{n:1/cap for n in other}}
            candidates.update({"_"+k:merge(base,other,previous[s],cap,k) for k in KINDS if k in arms or s+"_"+k in arms})
            previous[s]=set(base)|set(other)
            for k,w in candidates.items():
                target={(sgn,n):v for n,v in w.items()}
                if s+k in arms:orders[s+k][day]=target
                if k[1:] in arms and k:
                    code=k[1:]
                    vals=prem.xs(day) if day in priced else pd.Series(dtype=float)
                    weights=pd.Series(w,dtype=float)
                    residual=weights.dot(vals.reindex(weights.index).fillna(0))
                    value[code,s]=sgn*(market[i]*weights.sum()+residual)-(days[day]*.0835/365*weights.sum() if s=="S" else 0.)
                    targets[code,s]=target
        for k in [a for a in arms if a in KINDS]:
            decision="L" if value[k,"L"]>=value[k,"S"] else "S"
            orders[k][day]=targets[k,decision]
            records.append(dict(date=day,arm=k,side=decision,long=value[k,"L"],short=value[k,"S"]))
    save(OUT/f"{phase}_values.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[]
    for a in arms:
        result=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a.endswith("_SEED"):parent_check(phase,a[0],result[0])
        pairs.append(result)
    gate=characteristic.pure_gate
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in KINDS and gate(t,a,"BASE"),lambda t,a:gate(t,a,"BASE"))
    t=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    selected={}
    for s in ("L","S"):
        ok=[s+"_"+k for k in KINDS if s+"_"+k in arms and gate(t,s+"_"+k,s)]
        if ok:selected[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=selected,metrics=sha(OUT/f"{phase}_metrics.csv")))


def publish(attempt):
    src=MONTH/"source"
    files=[Path(p) for p in json.loads((MONTH/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([ROOT/"docs/research_20261203_side_specialist_blends_recovery.md",ROOT/"docs/research_20261203_side_specialist_blends_dates.md",MONTH/"fit.json",DYT/"selections/DYT_SELF_s44/lock.json",DYT/"report/weekly.parquet",P6/"report/weekly.parquet",
                  *(DYT/"scores/DYT_SELF_s44"/(p+".parquet") for p in ("validation","test"))])
    study.publish("side_specialist_blends",attempt,Path(__file__),ROOT/"docs/research_20261203_side_specialist_blends_protocol.md",
                  [src/n for n in ("run_offshore_equity.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json"],
                         "history":["complete.json","pure_history.json"]},prerequisite="offshore_equity_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
