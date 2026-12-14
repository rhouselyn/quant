"""Keep a magnitude-trained direction head with its own rankers, and identify influential stocks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_gaussian_direction as gaussian
import run_native_case_returns as cases
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
GAUSS=ROOT/"outputs/gaussian_direction_v1/a001"
CASES=ROOT/"outputs/native_case_returns_v1/a001"
ARMS=("PROXY20","PROXY40","ACT20","DELETE20")


def dump(name,data):
    save(OUT/name,lambda p:p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8"))


def deletion(tokens,beta):
    n=tokens.shape[1]
    assert n>1
    projection=tokens.astype(float)@beta
    return (projection.mean(1,keepdims=True)-projection)/(n-1)


def preflight():
    rng=np.random.default_rng(4)
    v=rng.normal(size=(3,10,7))
    b=rng.normal(size=7)
    d=deletion(v,b)
    for j in range(v.shape[1]):
        remove=np.delete(v,j,axis=1).mean(1)@b-v.mean(1)@b
        np.testing.assert_allclose(d[:,j],remove,rtol=0,atol=1e-12)
    old=json.loads((GAUSS/"fit.json").read_text())
    assert len(old["keep"])==774 and old["train_weeks"]==473
    dump("ready.json",dict(deletion_identity=True,dimensions=774,old=sha(GAUSS/"fit.json")))


def train():
    prior=cases.prior
    ds=pd.DatetimeIndex(json.loads((gaussian.ROSTER/"dates.json").read_text())["train"])
    f=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    ctx=f[f.date.isin(ds)].set_index(prior.KEY)
    ctx["amount"]=ctx.amount.where(ctx.observed)
    ctx["short_ok"]=True
    days,names,_,ids=cases.twins.roster(ctx)
    np.testing.assert_array_equal(days,ds)
    cal=pd.read_parquet(prior.TRAIN/"sessions.parquet").set_index("date").loc[ds]
    l=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=l.valid & np.isfinite(l.ret) & (l.decision_at<l.entry_at) & (l.entry_at<l.exit_at) & (l.exit_at<=l.label_available_at) & (l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    label=np.expm1(l[ok&l.date.isin(ds)].set_index(prior.KEY).ret)
    mapping={d:g.droplevel(0) for d,g in label.groupby(level=0)}
    y=[]
    for d,idx in zip(days,ids):
        ls,ss=idx[:20],idx[40:]
        ls,ss=names[ls[ls>=0]],names[ss[ss>=0]]
        r=mapping.get(d,pd.Series(dtype=float))
        a,b=r.reindex(ls),r.reindex(ss)
        if a.notna().sum()<16 or b.notna().sum()<8:
            y.append(np.nan)
            continue
        carry=.0835*(cal.loc[d,"exit_at"]-cal.loc[d,"entry_at"]).days/365*len(ss)/10
        y.append(a.sum()/20+b.sum()/10+carry)
    y=np.asarray(y)
    x,original=gaussian.arrays("train")
    use=np.isfinite(y)
    assert use.sum()>350 and x.shape==(473,774)
    model=gaussian.solve(x[use],y[use])
    dump("fit.json",dict(actual=model,original=sha(GAUSS/"fit.json"),weeks=int(use.sum()),dates=ds[use].strftime("%Y-%m-%d").tolist(),
                         target_corr=float(np.corrcoef(original[use],y[use])[0,1]),last_label=str(l.loc[ok&l.date.isin(ds[use]),"label_available_at"].max())))


def forecast(phase,frame):
    days,names,ids,groups,use,pooled=cases.observe(frame,phase)
    ds=days[use]
    blocks=[]
    for seed,v in zip(gaussian.SEEDS,pooled):
        if phase=="validation":
            tokens=torch.load(gaussian.PRIOR/f"val_{seed}.pt",weights_only=True).numpy()
        else:
            with np.load(gaussian.ROSTER/f"old_s{seed}_data.npz") as raw:
                tokens=raw["hx"]
        block=gaussian.pool(tokens)
        np.testing.assert_allclose(block[:,np.r_[np.arange(128),129+np.arange(128)]],v,atol=1e-12,rtol=0)
        blocks.append(tokens)
    x=np.column_stack([gaussian.pool(v) for v in blocks])
    state=json.loads((OUT/"fit.json").read_text())
    assert state["original"]==sha(GAUSS/"fit.json")
    proxy=gaussian.predict(json.loads((GAUSS/"fit.json").read_text()),x,"MEAN")
    if phase=="validation":
        ref=pd.read_csv(GAUSS/"validation_signals.csv",parse_dates=["date"]).set_index("date").MEAN.dropna()
        np.testing.assert_array_equal(ds,ref.index)
        np.testing.assert_allclose(proxy,ref.to_numpy(),atol=1e-12,rtol=0)
    model=state["actual"]
    signal=gaussian.predict(model,x,"MEAN")
    beta=np.zeros(774)
    beta[np.asarray(model["keep"],dtype=bool)]=np.asarray(model["MEAN"][1])/model["scale"]
    beta=beta.reshape(3,2,129)
    dl=sum(deletion(v[:,:40],b[0]) for v,b in zip(blocks,beta))
    dshort=sum(deletion(v[:,40:],b[1]) for v,b in zip(blocks,beta))
    np.testing.assert_allclose(dl.mean(1),0.,atol=1e-12)
    np.testing.assert_allclose(dshort.mean(1),0.,atol=1e-12)
    rows=[]
    for i,day in enumerate(ds):
        g=groups[np.flatnonzero(use)[i]]
        for side,idx,deviation in (("long",g[0],dl[i]),("short",g[1],dshort[i])):
            rows.extend(dict(date=day,side=side,symbol=names[k],leave_one_change=v) for k,v in zip(idx,deviation))
    save(OUT/f"{phase}_influence.parquet",lambda p:pd.DataFrame(rows).to_parquet(p,index=False))
    lv=(signal[:,None]+dl>0).mean(1)
    sv=(signal[:,None]+dshort>0).mean(1)
    f=pd.DataFrame(dict(date=ds,proxy=proxy,actual=signal,delete_long_vote=lv,delete_short_vote=sv,
                        max_long_change=abs(dl).max(1),max_short_change=abs(dshort).max(1))).set_index("date")
    save(OUT/f"{phase}_signals.csv",lambda p:f.to_csv(p))
    return days,names,ids,f


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS,"HALF"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    plans={a:{d:{} for d in signal.index} for a in arms}
    for d,z in signal.dropna().items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={(sgn,n):1/cap for n in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        ds,syms,ids,f=forecast(phase,frame)
        np.testing.assert_array_equal(ds,signal.index)
        for d,idx in zip(ds,ids):
            if d not in f.index:
                continue
            r=f.loc[d]
            for a in arms[1:]:
                if a=="HALF":
                    w=.5
                elif a=="DELETE20":
                    w=(r.delete_long_vote+r.delete_short_vote)/2
                else:
                    w=float((r.actual if a=="ACT20" else r.proxy)>0)
                n=40 if a=="PROXY40" else 20
                ls,ss=idx[:n],idx[40:]
                loc={}
                for s in syms[ls[ls>=0]]:
                    loc[s]=loc.get(s,0.)+w/n
                for s in syms[ss[ss>=0]]:
                    loc[s]=loc.get(s,0.)-(1-w)/10
                plans[a][d]={(1 if v>0 else -1,s):abs(v) for s,v in loc.items() if abs(v)>1e-12}
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and cases.prior.gate(t,a),cases.prior.gate)


def publish(attempt):
    src=CASES/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    deps.append(GAUSS/"source/run_gaussian_direction.py")
    files=[Path(k) for k in json.loads((CASES/"manifest.json").read_text())["files"] if not Path(k).is_relative_to(src)]
    prior=cases.prior
    files.extend([GAUSS/"fit.json",GAUSS/"validation_signals.csv",prior.TRAIN/"weekly.parquet",prior.TRAIN/"labels.parquet",prior.TRAIN/"sessions.parquet",
                  *(gaussian.PRIOR/f"val_{s}.pt" for s in gaussian.SEEDS)])
    study.publish("native_payoff_margin",attempt,Path(__file__),ROOT/"docs/research_20261203_native_payoff_margin_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","validation_influence.parquet"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite=["native_case_returns_a001_history","gaussian_direction_a001_history"])


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
