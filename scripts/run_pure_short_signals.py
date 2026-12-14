"""Fuse financial-announcement reactions and holder cost basis on the same short inventory."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pure_sleeve_study as pure
import run_cost_basis as cost
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ANN=pure.ANCHOR
TREE=ROOT/"outputs/cost_basis_v1/a001"
MATCH=ROOT/"outputs/residual_specialists_v1/a001"
RULES=("MEAN","AGREE","PRODUCT","ADAPT")


def combine(kind,b,a,c,weight):
    if kind=="MEAN":
        w=.5*(a+c)
    elif kind=="ADAPT":
        w=weight*a+(1-weight)*c
    elif kind=="PRODUCT":
        w=np.sqrt(a*c)
    else:
        da,dc=a-b,c-b
        w=b+np.where(da*dc>0,np.sign(da)*np.minimum(abs(da),abs(dc)),0.)
    return w*b.sum()/w.sum() if len(w) else w


def mix_weight(feedback,day):
    known=feedback[feedback.known.lt(day.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15))].tail(52)
    if len(known)<13:
        return .5,len(known)
    # Pressure-fee incremental weekly returns of two actual inventories, in percentage points.
    diff=100*(known.event-known.cost).sum()/(len(known)+26)
    return float(1/(1+np.exp(-np.clip(diff/.10,-2.,2.)))),len(known)


def evaluate(phase):
    if phase=="validation":
        rules=RULES
    else:
        lock=pure.read(OUT/"selection.json")
        assert lock["fit"]==sha(OUT/"fit.json") and lock["metrics"]==sha(OUT/"validation_metrics.csv")
        rules=[lock["selected"]["S"]] if lock["selected"]["S"] else []
    ref=pure.incumbent(phase,"S")
    books={"S":[ref]}
    if not rules:
        pure.finish(OUT,phase,books)
        return
    days=pd.DatetimeIndex(ref[0].date.unique()).sort_values()
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    announcement=pd.read_parquet(ANN/f"{phase}_events.parquet",filters=[("arm","=","S_TILT")])
    given={d:g.set_index("symbol").desired for d,g in announcement.groupby("date")}
    base={d:g.set_index("symbol").desired for d,g in ref[1].groupby("date")}
    cfg=pure.read(TREE/"fit.json")
    ft=cost.features(days)
    assert cfg["tree_sha"]==sha(TREE/"tree.pkl") and list(ft)==cfg["features"]
    model=pickle.loads((TREE/"tree.pkl").read_bytes())
    y=pd.Series(model.predict(ft.to_numpy()),index=ft.index)
    y=2*y.groupby(level="date").rank(pct=True)-1
    strength={d:g.droplevel("date") for d,g in y.groupby(level="date")}
    plans={k:{} for k in ["EVENT","COST",*rules]}
    components={}
    for d in days:
        b=base.get(d,pd.Series(dtype=float)).sort_index()
        a=given.get(d,pd.Series(dtype=float)).sort_index()
        assert a.index.equals(b.index) and np.isclose(a.sum(),b.sum())
        c=b*(1-.5*strength.get(d,pd.Series(dtype=float)).reindex(b.index).fillna(0.))
        if len(c):
            c*=b.sum()/c.sum()
        plans["COST"][d]={(-1,s):v for s,v in c.items()}
        plans["EVENT"][d]={(-1,s):v for s,v in a.items()}
        components[d]=(b,a,c)
    if phase=="validation":
        existing=pd.read_parquet(MATCH/"validation_stocks.parquet",filters=[("arm","=","S_COST")]).set_index(["date","symbol"]).sort_index().target
        rebuilt=pd.concat({d:abc[2] for d,abc in components.items()},names=["date","symbol"]).sort_index()
        assert existing.index.equals(rebuilt.index)
        np.testing.assert_allclose(existing,rebuilt,atol=1e-12,rtol=0)
    payments={}
    for k in ("EVENT","COST"):
        wk,_=study.ledger(OUT,phase,"component_"+k,frame,schedule,plans[k])
        payments[k.lower()]=wk[wk.fee.eq(30)].set_index("date").net
    cut=frame.groupby("date").label_available_at.max()
    mature=schedule.set_index("date").exit_at.dt.normalize()+pd.Timedelta(hours=18)
    pay=pd.DataFrame(payments)
    pay["known"]=cut.where(cut.gt(mature),mature)
    save(OUT/f"{phase}_feedback.parquet",lambda p:pay.to_parquet(p))
    past=pay if phase=="validation" else pd.concat([pd.read_parquet(OUT/"validation_feedback.parquet"),pay])
    trace=[]
    for d in days:
        b,a,c=components[d]
        w,n=mix_weight(past,d)
        for k in rules:
            v=combine(k,b.to_numpy(),a.to_numpy(),c.to_numpy(),w)
            assert (v>=0).all() and np.isclose(v.sum(),b.sum())
            plans[k][d]={(-1,s):z for s,z in zip(b.index,v)}
            trace.extend((d,k,s,bb,aa,cc,z,w,n) for s,bb,aa,cc,z in zip(b.index,b,a,c,v))
    for k in rules:
        books["S"].append(study.ledger(OUT,phase,"S_"+k,frame,schedule,plans[k]))
    cols=["date","rule","symbol","base","financial","cost_basis","combined","event_skill_weight","mature_weeks"]
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(trace,columns=cols).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    b=np.array([.2,.2,.2,.2]);a=np.array([.15,.25,.3,.1]);c=np.array([.25,.15,.24,.16])
    w=combine("AGREE",b,a,c,.5)
    np.testing.assert_allclose(w,[.2,.2,.24,.16])
    date=pd.Timestamp("2017-05-12",tz="Asia/Shanghai")
    h=pd.DataFrame(dict(known=[date+pd.Timedelta(days=1)],event=[9.],cost=[0.]))
    assert mix_weight(h,date.tz_localize(None))==(.5,0)
    pure.dump(OUT/"fit.json",dict(announcement=sha(ANN/"fit.json"),cost_tree=sha(TREE/"tree.pkl"),agreement=True))


def publish():
    files=[*pure.inputs(),ANN/"fit.json",TREE/"fit.json",TREE/"tree.pkl",cost.DAILY,MATCH/"validation_stocks.parquet"]
    deps=[ROOT/"scripts/pure_sleeve_study.py",TREE/"source/run_cost_basis.py",TREE/"source/run_cross_rank_expert.py",
          ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py"]
    study.publish("pure_short_signals","a001",Path(__file__),ROOT/"docs/research_20261204_pure_short_signals_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","validation_stocks.parquet","validation_feedback.parquet"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite="residual_specialists_a001_history")


if __name__=="__main__":
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    else:
        evaluate("test" if a=="history" else a)
