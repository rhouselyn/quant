"""Use per-stock agreement between two frozen equity rankers to allocate long positions."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import fit_tree, save, sha

ROOT=study.ROOT
OUT=Path(__file__).resolve().parent.parent
B0=ROOT/"outputs/linear_seed_ensemble_v1"
OLD=ROOT/"outputs/tail_rerank_v1/oof_source.parquet"
P6=ROOT/"outputs/p6_muon_linear_seeds_v1"
NEW=P6/"P6_MUON_SQRELU/seed42/oof_source.parquet"
ARMS=("BASE","CONFIRM","RANK","LEARN","PICK","MIX")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def features(names,b0,p6):
    assert set(names)==set(b0)==set(p6) and len(names)==len(set(names))
    def ranks(order):
        return pd.Series(np.arange(len(order)),index=order).reindex(names).to_numpy()
    b,p=ranks(b0),ranks(p6)
    n=max(len(b)-1,1)
    x=np.column_stack((b/n,p/n,20/(21+b),20/(21+p),abs(b-p)/n,(b<20)&(p<20)))
    return x,b,p


def training():
    key=["date","symbol"]
    extra=["long_r","decision_at","label_available_at","fold_cutoff"]
    a,b=(pd.read_parquet(f,columns=[*key,*extra,"score_long"]).set_index(key).sort_index() for f in (OLD,NEW))
    pd.testing.assert_frame_equal(a[extra],b[extra])
    frame=a.rename(columns={"score_long":"b0"}).assign(p6=b.score_long).reset_index()
    assert frame.decision_at.ge(frame.fold_cutoff).all()
    xx, yy, weight=[],[],[]
    for day,g in frame.groupby("date"):
        if g.label_available_at.max()>=pd.Timestamp("2018-01-01",tz="Asia/Shanghai"): continue
        g=g.dropna(subset=["b0","p6"]).sort_values("symbol")
        names=g.symbol.to_numpy()
        ranks=[g.sort_values([c,"symbol"],ascending=[False,True]).symbol.to_numpy() for c in ("b0","p6")]
        x,br,pr=features(names,*ranks)
        target=g.long_r.replace([np.inf,-np.inf],np.nan).rank(pct=True).to_numpy()
        valid=np.isfinite(target)&((br<80)|(pr<80))
        if valid.any():
            xx.append(x[valid]);yy.append(target[valid]);weight.append(np.full(valid.sum(),1./valid.sum()))
    w=np.concatenate(weight)
    return np.concatenate(xx),np.concatenate(yy),w/w.mean(),len(yy)


def holdings(arm,names,b_r,yhat):
    core=names[:20]
    if arm=="BASE": return {(1,s):.05 for s in core}
    if arm in ("PICK","MIX"):
        pool=names[:40]
        rank=pd.Series(yhat[:len(pool)]).rank(ascending=False,method="average").to_numpy()-1
        order=np.lexsort((pool,np.arange(len(pool))+rank))[:20]
        w={(1,pool[i]):.05 for i in order}
        if arm=="MIX":
            for s in core: w[1,s]=w.get((1,s),0.)+.05
            return {k:.5*v for k,v in w.items()}
        return w
    if arm=="CONFIRM":
        w=np.where(b_r[:len(core)]<20,1.5,.75)
    else:
        score=-b_r[:len(core)] if arm=="RANK" else yhat[:len(core)]
        r=pd.Series(score).rank().to_numpy()
        w=1+.5*((2*r-1)/len(core)-1)
    w=w/w.sum()*(len(core)/20)
    return {(1,s):v for s,v in zip(core,w)}


def preflight():
    assert sha(OLD)==json.loads((B0/"input_manifest.json").read_text())[str(OLD)]
    assert sha(NEW)==json.loads((P6/"oof_manifest.json").read_text())[str(NEW)]
    names=np.array([str(i) for i in range(60)])
    x,b,p=features(names,names[::-1],names)
    assert list(b[:2])==[59,58] and list(p[:2])==[0,1]
    for arm in ARMS:
        w=holdings(arm,names,b,x[:,2])
        assert np.isclose(sum(w.values()),1.) and min(w.values())>0
    rng=np.random.default_rng(42);x=rng.normal(size=(420,6));y=rng.uniform(size=len(x));w=np.ones(len(y))
    f=fit_tree(x,y,w,OUT/"smoke_full.pkl",6,3,6);path=OUT/"smoke_resume.pkl"
    fit_tree(x,y,w,path,3,3,6);r=fit_tree(x,y,w,path,6,3,6)
    np.testing.assert_array_equal(f.predict(x),r.predict(x))
    dump("ready.json",dict(ranks=True,recovery=True))


def train():
    x,y,w,days=training()
    assert days==408 and len(x)>30000
    tree=fit_tree(x,y,w,OUT/"tree.pkl",150)
    assert tree.n_iter_==150
    dump("fit.json",dict(rows=len(x),weeks=days,tree=sha(OUT/"tree.pkl")))


def evaluate(phase):
    sig=study.calendar(phase);frame,schedule,rosters=study.phase_inputs(phase,sig)
    arms=study.phase_arms(OUT,phase,ARMS)
    if len(arms)>1:
        model=json.loads((OUT/"fit.json").read_text())
        assert sha(OUT/"tree.pkl")==model["tree"]
        tree=pickle.loads((OUT/"tree.pkl").read_bytes())
        other=pd.read_parquet(B0/"orders"/phase/"direct/L20.parquet",columns=["date","symbol","score_long","score_short"])
        other=other.dropna(subset=["score_long","score_short"])
        b0={d:g.sort_values(["score_long","symbol"],ascending=[False,True]).symbol.to_numpy() for d,g in other.groupby("date")}
    orders={a:{} for a in arms}
    for day,signal in sig.items():
        if pd.isna(signal) or signal<=0:
            fixed={} if pd.isna(signal) else {(-1,s):.1 for s in rosters[day,"short"][:10]}
            for a in arms: orders[a][day]=fixed
            continue
        names=np.array(rosters[day,"long"])
        br=y=None
        if len(arms)>1:
            x,br,_=features(names,b0[day],names)
            y=tree.predict(x)
        for arm in arms: orders[arm][day]=holdings(arm,names,br,y)
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs)


def publish(attempt):
    src=ROOT/"outputs/cross_rank_expert_v1/a001/source"
    deps=[src/"rank_risk_parent.py",src/"run_cross_rank_expert.py"]
    inputs=[OLD,NEW,B0/"input_manifest.json",P6/"oof_manifest.json",B0/"all_validation_locked.json",
            *[B0/"orders"/p/"direct/L20.parquet" for p in ("validation","test")]]
    study.publish("stock_agreement",attempt,Path(__file__),ROOT/"docs/research_20261202_stock_agreement_protocol.md",deps,inputs,
                  {"preflight":["ready.json"],"train":["fit.json","tree.pkl"],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish":publish(sys.argv[2])
        else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
