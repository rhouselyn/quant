"""Combine two independently verified short stock models at a shared nominal exposure."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
CONV=ROOT/"outputs/pure_backbone_execution_v1/a002"
LOCAL=ROOT/"outputs/pure_short_underwater_v1/a001"
RULES=("AVERAGE","CONFIRM","DISAGREE")


def load(path,phase,arm):
    f=[]
    for kind in ("weeks","events"):
        p=path/f"{phase}_{kind}.parquet"
        assert sha(p)==pure.read(path/"complete.json")["files"][p.name]
        f.append(pd.read_parquet(p,filters=[("arm","=",arm)]))
    return f


def mix(base,conv,local,mode):
    if len(base)==0:
        return base.copy()
    if mode=="AVERAGE":
        return (conv+local)*.5
    x,y=conv-base,local-base
    if mode=="CONFIRM":
        change=np.where(x*y>0,np.sign(x)*np.sqrt(np.abs(x*y)),0.)
    else:
        # An equally weighted signal with stock-level discount when the experts materially disagree.
        strength=1/(1+2*np.abs(x-y)/base)
        change=(x+y)*.5*strength
    w=base+change
    assert (w>=0).all()
    return w*base.sum()/w.sum()


def evaluate(phase):
    selected=pure.requested(OUT,phase,RULES)["S"]
    primary=load(CONV,phase,"S_DIRECT90")
    rival=load(LOCAL,phase,"S_STATIC90")
    books={"S":[tuple(f.assign(arm="S") for f in primary),tuple(f.assign(arm="SLOCAL") for f in rival)]}
    records=[]
    if selected:
        days=pd.DatetimeIndex(sorted(primary[0].date.unique()))
        frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
        original=pure.incumbent(phase,"S")[1]
        inventories=[{d:g.set_index("symbol").desired.sort_index() for d,g in f.groupby("date")}
                     for f in (original,primary[1],rival[1])]
        for k in selected:
            plans={}
            for d in days:
                b,a,c=[f.get(d,pd.Series(dtype=float)) for f in inventories]
                b=b*.9
                assert b.index.equals(a.index) and b.index.equals(c.index)
                assert np.isclose(b.sum(),a.sum()) and np.isclose(b.sum(),c.sum())
                w=mix(b,a,c,k)
                plans[d]={(-1,s):v for s,v in w.items()}
                records.extend((d,k,s,bv,av,cv,v) for s,bv,av,cv,v in zip(b.index,b,a,c,w))
            books["S"].append(study.ledger(OUT,phase,"S_"+k,frame,schedule,plans))
    save(OUT/(phase+"_weights.parquet"),lambda p:pd.DataFrame(records,columns=[
         "date","rule","symbol","equal_budget","conv","local","target"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    b=pd.Series([.2,.2,.2,.2]);a=pd.Series([.1,.3,.25,.15]);c=pd.Series([.3,.1,.3,.1])
    for k in RULES:
        v=mix(b,a,c,k)
        assert np.isclose(v.sum(),b.sum()) and v.ge(0).all()
    np.testing.assert_allclose(mix(b,a,c,"CONFIRM").iloc[:2],b.iloc[:2])
    assert pure.read(CONV/"complete.json")["accepted"]["S"]=="S_DIRECT90"
    assert pure.read(LOCAL/"complete.json")["accepted"]["S"]=="S_STATIC90"
    pure.dump(OUT/"fit.json",dict(convolution=sha(CONV/"complete.json"),additive=sha(LOCAL/"complete.json"),rules=RULES))


def publish():
    source=CONV/"source"
    deps=[source/f for f in ("pure_sleeve_study.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    inputs=pure.inputs()
    for p in (CONV,LOCAL):
        inputs.extend([p/"complete.json",*[p/(ph+"_"+kind+".parquet") for ph in ("validation","test") for kind in ("weeks","events")]])
    study.publish("pure_short_verified_blend","a001",Path(__file__),ROOT/"docs/research_20261204_pure_short_verified_blend_protocol.md",
                  deps,inputs,{"preflight":["fit.json"],"validation":["selection.json","validation_weights.parquet"],
                               "history":["complete.json","test_metrics.csv"]},
                  prerequisite=["pure_backbone_execution_a002_history","pure_short_underwater_a001_history"])


if __name__=="__main__":
    a=sys.argv[1]
    if a in ("publish","preflight"):
        {"publish":publish,"preflight":preflight}[a]()
    else:
        evaluate("test" if a=="history" else a)

