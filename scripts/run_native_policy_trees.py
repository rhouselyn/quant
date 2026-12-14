"""Fit shallow monetary-regret trees on each native ranker's own historical baskets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
COLS=["ret5","ret20","vol20"]
FEATURES=[group+"_"+f for group in ("long","short","market") for f in COLS]
MODES=("EMP","ROBUST")
ARMS=(*MODES,"DUAL")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def describe(rule):
    return {"feature":FEATURES[rule[0]],"threshold":rule[1]} if rule is not None else {}


def branches(mask,splits,pred,group,loss,min_leaf):
    trees=[dict(action=0),dict(action=1)]
    actions=[np.zeros(len(mask),bool),np.ones(len(mask),bool)]
    for (idx,cut),split in zip(splits,pred):
        if min((mask&split).sum(),(mask&~split).sum())<min_leaf:continue
        for low in (0,1):
            trees.append(dict(**describe((idx,cut)),low=low,high=1-low))
            actions.append(~split if not low else split)
    a=np.array(actions)
    # Both realized actions are observed in training, so each branch's cost adds exactly by year.
    scores=(np.where(a,loss[:,1],loss[:,0])*mask)@group
    return trees,scores


def objectives(cost,weight):
    ratios=cost/weight
    n=int(np.ceil(len(weight)/4))
    return dict(EMP=cost.sum(axis=-1)/weight.sum(),ROBUST=np.sort(ratios,axis=-1)[...,-n:].mean(axis=-1))


def fit_tree(x,gap,years,min_leaf=26):
    median=np.nanmedian(x,axis=0)
    assert np.isfinite(median).all() and np.isfinite(gap).all()
    x=np.where(np.isfinite(x),x,median)
    splits=[(j,float(v)) for j in range(x.shape[1]) for v in np.unique(np.percentile(x[:,j],[25,50,75]))]
    pred=[x[:,j]<=v for j,v in splits]
    group=(years[:,None]==np.unique(years)).astype(float)
    denom=abs(gap)@group
    assert (denom>0).all()
    loss=np.stack([np.maximum(gap,0),np.maximum(-gap,0)],axis=1)
    all_rows=np.ones(len(x),bool)
    direct,costs=branches(all_rows,splits,pred,group,loss,min_leaf)
    best={}
    for mode,v in objectives(costs,denom).items():
        k=int(np.argmin(v));best[mode]=(float(v[k]),direct[k],costs[k])
    for rule,mask in zip(splits,pred):
        if min(mask.sum(),(~mask).sum())<min_leaf:continue
        left,a=branches(mask,splits,pred,group,loss,min_leaf)
        right,b=branches(~mask,splits,pred,group,loss,min_leaf)
        costs=a[:,None,:]+b[None,:,:]
        for mode,v in objectives(costs,denom).items():
            i,j=np.unravel_index(np.argmin(v),v.shape)
            if v[i,j]<best[mode][0]:
                best[mode]=(float(v[i,j]),dict(**describe(rule),low=left[i],high=right[j]),costs[i,j])
    return dict(median=median.tolist(),years=np.unique(years).tolist(),models={
        k:dict(objective=v[0],tree=v[1],loss_by_year=(v[2]/denom).tolist()) for k,v in best.items()})


def route(x,tree):
    if isinstance(tree,int):return tree
    if "action" in tree:return tree["action"]
    return route(x,tree["low"] if x[FEATURES.index(tree["feature"])]<=tree["threshold"] else tree["high"])


def preflight():
    x=np.repeat(np.arange(4.),6)[:,None]
    years=np.tile([2000,2001,2002],8)
    gap=np.where(x[:,0]<=1,1.,-1.)
    fit=fit_tree(x,gap,years,min_leaf=2)
    for v in fit["models"].values():
        assert v["objective"]<1e-12
        np.testing.assert_array_equal([route(row,v["tree"]) for row in x],gap>0)
    loss=np.array([2.,-1.,3.,-3.,1.,2.]*4)
    fitted=fit_tree(x,loss,years,min_leaf=2)
    # Every constant-on-group labeling is reachable for four equally sized levels in a depth-two tree.
    expected={k:1. for k in MODES}
    for bits in range(16):
        choose=(bits>>x[:,0].astype(int))&1
        missed=np.where(choose,np.maximum(-loss,0),np.maximum(loss,0))
        group=np.unique(years)
        val=objectives(np.array([missed[years==y].sum() for y in group]),np.array([abs(loss[years==y]).sum() for y in group]))
        for k in MODES:expected[k]=min(expected[k],val[k])
    for k in MODES:np.testing.assert_allclose(fitted["models"][k]["objective"],expected[k],atol=1e-12)
    dump("ready.json",dict(brute_force=True,known_policy=True))


def features(directory,dates,books):
    panel=pd.read_parquet(directory/"weekly.parquet",columns=[*prior.KEY,"observed",*COLS])
    panel=panel[panel.observed & panel.date.isin(dates)].set_index(prior.KEY)[COLS].replace([np.inf,-np.inf],np.nan)
    result=[]
    available=set(panel.index.get_level_values(0).unique())
    for d,(long,short) in zip(dates,books):
        f=panel.xs(d) if d in available else panel.iloc[:0].droplevel(0)
        result.append(np.r_[f.reindex(long).mean(),f.reindex(short).mean(),f.mean()])
    return np.array(result)


def train():
    d=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    d=d[d.date.lt("2018-01-01")].set_index(prior.KEY)
    d["amount"]=d.amount.where(d.observed);d["short_ok"]=True
    labels=pd.read_parquet(prior.TRAIN/"labels.parquet")
    v=(labels.valid & np.isfinite(labels.ret) & labels.decision_at.lt(labels.entry_at) & labels.entry_at.lt(labels.exit_at)
       & labels.exit_at.le(labels.label_available_at) & labels.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    label=np.expm1(labels[v].set_index(prior.KEY).ret)
    fits={}
    for seed in native.SEEDS:
        dates,_,books,y=native.extract(seed,d,label)
        ok=np.isfinite(y).all(axis=1)
        x=features(prior.TRAIN,dates,books)
        gap=y[ok,0]-y[ok,1]+.0835*7/365
        fits[str(seed)]=dict(weeks=int(ok.sum()),**fit_tree(x[ok],gap,dates.year.to_numpy()[ok]))
        print("fit",seed,int(ok.sum()),flush=True)
    dump("fit.json",dict(features=FEATURES,fits=fits))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal)
    orders={a:{d:{} for d in signal.index} for a in arms}
    for day,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sign,s):1/cap for s in original.get((day,side),[])[:cap]}
    records=[]
    fits=json.loads((OUT/"fit.json").read_text())["fits"]
    for seed in (native.SEEDS if len(arms)>1 else ()):
        dates,_,books,_=native.extract(seed,frame.set_index(prior.KEY)[["amount","short_ok"]])
        np.testing.assert_array_equal(dates,signal.index)
        x=features(prior.STANDARD/("validation" if phase=="validation" else "history"),dates,books)
        state=fits[str(seed)]
        x=np.where(np.isfinite(x),x,state["median"])
        for row,day,(ls,ss) in zip(x,dates,books):
            for arm in arms[1:]:
                used=MODES if arm=="DUAL" else (arm,)
                w=sum(route(row,state["models"][k]["tree"]) for k in used)/len(used)
                records.append(dict(date=day,seed=seed,arm=arm,long_share=w))
                target=orders[arm][day]
                for names,sign,cap,frac in ((ls,1,20,w),(ss,-1,10,1-w)):
                    if frac:
                        for name in names:target[sign,name]=target.get((sign,name),0.)+frac/(3*cap)
    save(OUT/f"{phase}_shares.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,k,frame,schedule,orders[k]) for k in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=ROOT/"outputs/native_sleeves_v1/a001/source"
    inputs=[*(native.cache(seed) for seed in native.SEEDS),*(prior.TRAIN/n for n in ("weekly.parquet","labels.parquet","manifest.json")),
            *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("native_policy_trees",attempt,Path(__file__),ROOT/"docs/research_20261203_native_policy_trees_protocol.md",
                  [src/n for n in ("run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  inputs,{"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                          "history":["complete.json","test_metrics.csv"]},prerequisite="native_sleeves_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
