"""Choose between native books using actual, separated historical payoff analogs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_native_sleeves as native
import run_native_twins as twins
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ARCH=ROOT/"outputs/bce_old_roster_vectors_v1"
ARMS=("PCA","PAY","YEARS","CONFIRM")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def pool(x):
    return np.column_stack([x[:,:40,:128].mean(1,dtype=float),x[:,40:,:128].mean(1,dtype=float)])


def metric(x,y):
    med=x.mean(0);sd=np.maximum(x.std(0),1e-5)
    z=np.clip((x-med)/sd,-5,5)
    offset=z.mean(0)
    z=z-offset
    _,_,vh=np.linalg.svd(z,full_matrices=False)
    target=np.column_stack([np.maximum(y,0),np.maximum(-y,0)])
    beta=np.linalg.solve(z.T@z+len(z)*np.eye(z.shape[1]),z.T@(target-target.mean(0)))
    return dict(center=med.tolist(),sd=sd.tolist(),offset=offset.tolist(),pc=vh[:3].T.tolist(),
                beta=beta.tolist(),bias=target.mean(0).tolist())


def project(x,m,kind):
    z=np.clip((x-m["center"])/m["sd"],-5,5)-m["offset"]
    return z@m["pc"] if kind=="PCA" else z@m["beta"]+m["bias"]


def nearest(distance,dates,kind):
    order=np.argsort(distance,kind="stable")
    ix=[]
    for j in order:
        if kind=="YEARS":
            if any(dates[k].year==dates[j].year for k in ix):continue
        elif any(abs((dates[k]-dates[j]).days)<28 for k in ix):continue
        ix.append(int(j))
        if kind!="YEARS" and len(ix)==12:break
    assert len(ix)>=3
    return ix


def preflight():
    days=pd.date_range("2001-01-05",periods=473,freq="7D")
    dist=np.arange(473,dtype=float)
    idx=nearest(dist,days,"PAY")
    assert len(idx)==12 and np.diff(days[idx].to_numpy()).min()>=np.timedelta64(28,"D")
    years=nearest(dist,days,"YEARS");assert len(years)==len(set(days.year))
    rr=np.random.default_rng(42);x=rr.normal(size=(60,12));y=rr.normal(size=60)
    m=metric(x,y);q=project(x[:1],m,"PAY")
    order=rr.permutation(len(y));v=project(x[:1],metric(x[order],y[order]),"PAY")
    np.testing.assert_allclose(q,v,atol=1e-12)
    assert np.mean(np.full(12,-.01))+.001<0 and np.mean(np.full(12,-.01))+.02>0
    dump("ready.json",dict(spacing=True,independent_years=True,permutation=True,carry_sign=True))


def train():
    days=pd.DatetimeIndex(json.loads((ARCH/"dates.json").read_text())["train"])
    assert len(days)==473 and days.is_unique and days.max()<pd.Timestamp("2018")
    xx={};y=None
    for s in native.SEEDS:
        with np.load(ARCH/f"old_s{s}_data.npz") as f:
            xx[s]=pool(f["base"])
            g=f["y"].astype(float)-.08/52
            if y is not None:np.testing.assert_array_equal(y,g)
            y=g
    folds=[]
    for parity in (0,1):
        fit=days.year%2==parity;donor=~fit
        assert set(days[fit].year).isdisjoint(days[donor].year)
        models=[metric(xx[s][fit],y[fit]) for s in native.SEEDS]
        banks={}
        for kind in ("PCA","PAY"):
            z=np.column_stack([project(xx[s][donor],m,kind) for s,m in zip(native.SEEDS,models)])
            scale=np.maximum(z.std(0),1e-8)
            banks[kind]=dict(scale=scale.tolist(),points=(z/scale).tolist())
        folds.append(dict(models=models,banks=banks,days=[str(d.date()) for d in days[donor]],payoff=y[donor].tolist(),
                          fit_weeks=int(fit.sum()),donor_weeks=int(donor.sum())))
    dump("fit.json",dict(folds=folds,first=str(days.min().date()),last=str(days.max().date())))


def observe(frame,phase):
    import rank_risk_parent as rank
    ctx=frame.set_index(prior.KEY)[["amount","short_ok"]]
    days,names,ix,ids=twins.roster(ctx)
    scores=[]
    for s in native.SEEDS:
        with np.load(native.cache(s)) as f:
            available=f["available"][ix]
            scores.append(rank.standard_scores(f["score"][ix],available))
    groups=rank.groups_for(dict(score=np.mean(scores,axis=0),available=available,symbols=names.to_numpy()),days)
    groups=[(l[:40],ss[:10]) for l,ss in groups]
    use=np.array([len(l)==40 and len(ss)==10 for l,ss in groups])
    check=pd.DatetimeIndex(json.loads((ARCH/"dates.json").read_text())[phase])
    check_ix=days[use].get_indexer(check)
    assert (check_ix>=0).all()
    arrays=[]
    for s in native.SEEDS:
        with np.load(native.cache(s)) as f:
            z=f["z"][ix[use,None],np.stack([np.r_[*g] for g,ok in zip(groups,use) if ok])]
        with np.load(ARCH/f"old_s{s}_data.npz") as f:
            np.testing.assert_array_equal(z[check_ix],f["vx" if phase=="validation" else "hx"][:,:,:128])
        arrays.append(pool(z))
    return days,names,ids,groups,use,arrays


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    orders={a:{d:{} for d in signal.index} for a in arms};logs=[];summary=[]
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        if pd.notna(z):orders["BASE"][d]={(sgn,n):1/cap for n in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        dates,names,ids,groups,use,arrays=observe(frame,phase)
        np.testing.assert_array_equal(dates,signal.index)
        state=json.loads((OUT/"fit.json").read_text())
        cost=frame.groupby("date").borrow_days.first()*.0835/365
        values={a:[] for a in arms[1:]}
        for fold,part in enumerate(state["folds"]):
            dd=pd.DatetimeIndex(part["days"]);y=np.asarray(part["payoff"])
            for a in arms[1:]:
                k="PCA" if a=="PCA" else "PAY"
                bank=part["banks"][k]
                q=np.column_stack([project(x,m,k) for x,m in zip(arrays,part["models"])])/bank["scale"]
                z=np.asarray(bank["points"]);v=[]
                for day,row in zip(dates[use],q):
                    ds=np.sqrt(np.mean((z-row)**2,axis=1));sel=nearest(ds,dd,a)
                    v.append(float(y[sel].mean()))
                    logs.extend(dict(date=day,arm=a,fold=fold,case=dd[i],distance=ds[i],gross_gap=y[i]) for i in sel)
                values[a].append(v)
        for a,folds in values.items():
            for j,i in enumerate(np.flatnonzero(use)):
                d=dates[i];v=np.asarray([f[j] for f in folds])+cost[d]
                take_long=bool((v>=0).any() if a=="CONFIRM" else v.mean()>=0)
                ls,ss=[n[n>=0] for n in np.split(ids[i],[40])]
                chosen,sign,cap=(ls,1,40) if take_long else (ss,-1,10)
                orders[a][d]={(sign,names[k]):1/cap for k in chosen}
                summary.append(dict(date=d,arm=a,left=v[0],right=v[1],carry=cost[d],long_action=take_long,
                                    long_overlap=len(set(groups[i][0])&set(ls)),short_overlap=len(set(groups[i][1])&set(ss))))
    save(OUT/f"{phase}_cases.parquet",lambda p:pd.DataFrame(logs).to_parquet(p,index=False))
    save(OUT/f"{phase}_payoffs.csv",lambda p:pd.DataFrame(summary).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=ROOT/"outputs/native_twins_v1/a001/source"
    inputs=[ARCH/"dates.json",*(ARCH/f"old_s{s}_data.npz" for s in native.SEEDS),*(native.cache(s) for s in native.SEEDS),
            *(ROOT/"data/margin_eligibility").glob("*Q*.json")]
    deps=[src/n for n in ("run_native_twins.py","run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("native_case_returns",attempt,Path(__file__),ROOT/"docs/research_20261203_native_case_returns_protocol.md",
                  deps,inputs,{"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite="native_twins_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
