"""Price each encoder's own holdings in its own pretrained leg representation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
ARCH = ROOT/"outputs/bce_old_roster_vectors_v1"
RAW = ROOT/"outputs/bce_resample_low_grid_v1"
ARMS = ("RAW","AXIS","LEG","REJECT")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def representation(cp,pooled):
    x=torch.as_tensor(pooled,dtype=torch.float32)
    s=cp["state"]
    def dense(v,k):
        return F.linear(v,s[k+".weight"],s[k+".bias"])
    def norm(v,k):
        return F.layer_norm(v,(32,),s[k+".weight"],s[k+".bias"])
    h=norm(dense((x-cp["mu"])/cp["sd"],"proj"),"norm")
    z=norm(h+dense(F.gelu(dense(h,"ffn.0")),"ffn.2"),"final_norm")
    axes=(z*s["output.weight"].reshape(1,2,32)).sum(-1)
    return z.numpy().astype(float),axes.numpy().astype(float),float(s["output.bias"].item())


def input_means(x):
    side=np.broadcast_to([1.,-1.],(len(x),2))[:,:,None]
    return np.concatenate([x[:,:256].reshape(-1,2,128),side],axis=-1)


def model_path(seed):
    return RAW/f"fixed_5_{seed}.pt"


def train_head(x,y):
    mean=x.mean(0);sd=np.maximum(x.std(0),1e-6)
    z=np.clip((x-mean)/sd,-5,5);center=z.mean(0);a=z-center
    coef=np.linalg.solve(a.T@a+len(a)*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return dict(mean=mean.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=float(y.mean()-center@coef))


def estimate(x,m):
    return np.clip((x-m["mean"])/m["sd"],-5,5)@m["coef"]+m["bias"]


def netted(orders):
    sums={}
    for n,amount in orders:
        sums[n]=sums.get(n,0.)+amount
    return {(1 if v>0 else -1,n):abs(v) for n,v in sums.items() if abs(v)>1e-12}


def preflight():
    days=pd.to_datetime(json.loads((ARCH/"dates.json").read_text())["validation"])
    signals=[];recon=[]
    for seed in native.SEEDS:
        cp=torch.load(model_path(seed),weights_only=True)
        with np.load(ARCH/f"old_s{seed}_data.npz") as f:
            raw=f["vx"];pooled=np.stack([raw[:,:40].mean(1,dtype=float),raw[:,40:].mean(1,dtype=float)],axis=1)
        z,a,b=representation(cp,pooled);v=a.sum(1)+b;signals.append(v)
        original=z.reshape(len(z),64)@cp["state"]["output.weight"].numpy().reshape(-1)+b
        recon.append(float(abs(v-original).max()))
    ref=study.calendar("validation").reindex(days);v=np.mean(signals,axis=0)
    assert ref.notna().all() and len(ref)==123
    np.testing.assert_allclose(v,ref.to_numpy(),atol=2e-6,rtol=1e-6)
    assert netted([("X",.1),("X",-.1),("Y",-.3)])=={(-1,"Y"):.3}
    dump("ready.json",dict(weeks=len(days),reference_error=float(abs(v-ref.to_numpy()).max()),additivity=recon))


def train():
    c=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    c=c[c.date.lt("2018")].set_index(prior.KEY);c["amount"]=c.amount.where(c.observed);c["short_ok"]=True
    l=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=l.valid & np.isfinite(l.ret) & (l.decision_at<l.entry_at) & (l.entry_at<l.exit_at) & (l.exit_at<=l.label_available_at) & (l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    labels=np.expm1(l[ok].set_index(prior.KEY).ret)
    exclude=pd.to_datetime(json.loads((ARCH/"dates.json").read_text())["train"])
    models={}
    for seed in native.SEEDS:
        days,x,_,y=native.extract(seed,c,labels)
        usable=np.isfinite(y).all(1)&~days.isin(exclude)
        assert usable.sum()>=200 and not set(days[usable]).intersection(exclude)
        cp=torch.load(model_path(seed),weights_only=True);z,a,_=representation(cp,input_means(x[usable]))
        models[str(seed)]={k:[train_head(u[:,j],y[usable,j]) for j in (0,1)] for k,u in (("AXIS",a[:,:,None]),("LEG",z))}
        models[str(seed)]["dates"]=[d.date().isoformat() for d in days[usable]]
    dump("fit.json",dict(models=models,excluded=len(exclude),last_available=str(l.loc[ok,"label_available_at"].max())))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal);plans={a:{} for a in arms}
    for d,u in signal.items():
        side,sgn,cap=("long",1,20) if u>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(u) else {(sgn,n):1/cap for n in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        members={a:{d:[] for d in signal.index} for a in arms[1:]};logs=[];books_out=[];notional=[]
        models=json.loads((OUT/"fit.json").read_text())["models"]
        c=frame.set_index(prior.KEY)[["amount","short_ok"]];costs=frame.groupby("date").borrow_days.first()*.0835/365
        for seed in native.SEEDS:
            days,x,books,_=native.extract(seed,c)
            np.testing.assert_array_equal(days,signal.index)
            z,axes,b=representation(torch.load(model_path(seed),weights_only=True),input_means(x))
            m=models[str(seed)]
            pred={k:np.column_stack([estimate(v[:,j],m[k][j]) for j in (0,1)])
                  for k,v in (("AXIS",axes[:,:,None]),("LEG",z))}
            for i,(d,(ls,ss)) in enumerate(zip(days,books)):
                cost=costs[d]*len(ss)/10;raw=bool(axes[i].sum()+b>0)
                for s,names in (("long",ls),("short",ss)):
                    books_out.extend(dict(date=d,seed=seed,side=s,symbol=n) for n in names)
                for a in arms[1:]:
                    long=raw if a in ("RAW","REJECT") else pred[a][i,0]>=pred[a][i,1]-cost
                    if not ss:long=True
                    if not ls:long=False
                    cash=a=="REJECT" and (pred["LEG"][i,0] if long else pred["LEG"][i,1]-cost)<=0
                    ns,wt=(ls,1/60) if long else (ss,-1/30)
                    if not cash:members[a][d].extend((n,wt) for n in ns)
                    logs.append(dict(date=d,seed=seed,arm=a,long_axis=axes[i,0],short_axis=axes[i,1],bias=b,
                                     axis_long=pred["AXIS"][i,0],axis_short=pred["AXIS"][i,1],leg_long=pred["LEG"][i,0],
                                     leg_short=pred["LEG"][i,1],borrow=cost,action="cash" if cash else ("long" if long else "short")))
        for a,weekly in members.items():
            for d,orders in weekly.items():
                plans[a][d]=netted(orders)
                notional.append(dict(date=d,arm=a,gross_before=sum(abs(w) for _,w in orders),gross_after=sum(plans[a][d].values())))
        save(OUT/f"{phase}_accounts.parquet",lambda p:pd.DataFrame(logs).to_parquet(p,index=False))
        save(OUT/f"{phase}_books.parquet",lambda p:pd.DataFrame(books_out).to_parquet(p,index=False))
        save(OUT/f"{phase}_netting.csv",lambda p:pd.DataFrame(notional).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    parent=ROOT/"outputs/native_sleeves_v1/a001";src=parent/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[Path(p) for p in json.loads((parent/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([ARCH/"dates.json",*(ARCH/f"old_s{s}_data.npz" for s in native.SEEDS),*(model_path(s) for s in native.SEEDS)])
    study.publish("self_priced_accounts",attempt,Path(__file__),ROOT/"docs/research_20261203_self_priced_accounts_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","validation_accounts.parquet"],
                  "history":["complete.json","test_metrics.csv"]},prerequisite="native_sleeves_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
