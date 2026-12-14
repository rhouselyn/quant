"""Train separate additive per-stock payoff curves for each native long and short book."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
STOCK=["ret5","ret20","vol20","d_on","d_in","amount_z20"]
FEATURES=["rank",*STOCK,"m_ret5","m_ret20","m_vol20"]
ARMS=("HUBER","MEAN","ADVERSE","DUAL")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def rows(directory,dates,books):
    panel=pd.read_parquet(directory/"weekly.parquet",columns=[*prior.KEY,"observed",*STOCK])
    panel=panel[panel.observed & panel.date.isin(dates)].set_index(prior.KEY)[STOCK].replace([np.inf,-np.inf],np.nan)
    context=panel.groupby(level=0)[STOCK[:3]].mean().add_prefix("m_")
    records=[]
    for d,(ls,ss) in zip(dates,books):
        for side,names,cap in (("L",ls,20),("S",ss,10)):
            records.extend((d,n,side,i/(cap-1)) for i,n in enumerate(names))
    return (pd.DataFrame(records,columns=[*prior.KEY,"side","rank"]).join(panel,on=prior.KEY,validate="many_to_one")
            .join(context,on="date",validate="many_to_one"))


def design(frame,scale):
    z=np.nan_to_num(np.clip((frame[FEATURES].to_numpy()-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.concatenate([z,*[np.maximum(z-k,0) for k in (-1,0,1)]],axis=1),dtype=torch.float32)


def ordered(raw):
    center,down,up=raw.unbind(-1)
    return torch.stack([center-F.softplus(down),center,center+F.softplus(up)],dim=1)


def objective(values,y,weights,mode):
    if mode=="HUBER":
        return (F.huber_loss(values[:,0],y,delta=2.,reduction="none")*weights).mean()
    error=y[:,None]-ordered(values)
    tau=error.new_tensor([.25,.5,.75])
    return ((torch.where(error>=0,tau,1-tau)*error.square()).mean(1)*weights).mean()


def fit(x,y,w,mode,path,steps):
    torch.manual_seed(42);net=nn.Linear(x.shape[1],1 if mode=="HUBER" else 3)
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01);start=0
    if path.exists():
        cp=torch.load(path,weights_only=True);net.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for step in range(start+1,steps+1):
        loss=objective(net(x),y,w,mode);assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==steps:
            save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=step,loss=loss.item()),p))
    return net


def preflight():
    tau=torch.tensor([.25,.5,.75])
    pt=(2*tau-1).requires_grad_()
    err=torch.tensor([[-1.],[1.]])-pt
    (torch.where(err>=0,tau,1-tau)*err.square()).mean().backward()
    np.testing.assert_allclose(pt.grad.numpy(),0,atol=1e-7)
    assert torch.all(ordered(torch.randn(50,3)).diff(dim=1)>0)
    for m in ("HUBER","EXPECTILE"):
        x=torch.ones((12,4));y=torch.ones(12);w=torch.ones(12)
        a=fit(x,y,w,m,OUT/(m+"_smoke.pt"),11);path=OUT/(m+"_restart.pt")
        fit(x,y,w,m,path,3);b=fit(x,y,w,m,path,11)
        assert all(torch.equal(v,q) for v,q in zip(a.parameters(),b.parameters()))
    dump("ready.json",dict(two_point=True,noncrossing=True,resume=True))


def train():
    d=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    d=d[d.date.lt("2018")].set_index(prior.KEY);d["amount"]=d.amount.where(d.observed);d["short_ok"]=True
    lab=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=(lab.valid & np.isfinite(lab.ret) & lab.decision_at.lt(lab.entry_at) & lab.entry_at.lt(lab.exit_at)
        & lab.exit_at.le(lab.label_available_at) & lab.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    label=np.expm1(lab[ok].set_index(prior.KEY).ret).rename("realized")
    models={}
    for seed in native.SEEDS:
        dates,_,books,_=native.extract(seed,d)
        table=rows(prior.TRAIN,dates,books).join(label,on=prior.KEY)
        table=table[np.isfinite(table.realized)&table[STOCK].notna().any(axis=1)]
        for side,sign,n in (("L",1,16),("S",-1,8)):
            f=table[table.side.eq(side)]
            f=f[f.groupby("date").realized.transform("size")>=n]
            y=torch.tensor(sign*f.realized.to_numpy()*100,dtype=torch.float32)
            lo,med,hi=np.nanpercentile(f[FEATURES],[25,50,75],axis=0)
            scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
            x=design(f,scale);w=1/f.groupby("date").realized.transform("size").to_numpy()
            w=torch.tensor(w/w.mean(),dtype=torch.float32);name=f"s{seed}_{side}"
            item=dict(scale=scale,rows=len(f),weeks=int(f.date.nunique()),weights={})
            assert item["weeks"]>600
            for mode in ("HUBER","EXPECTILE"):
                path=OUT/f"{name}_{mode}.pt";fit(x,y,w,mode,path,200);item["weights"][mode]=sha(path)
            models[name]=item
            print("fit",name,len(f),flush=True)
    dump("fit.json",dict(features=FEATURES,models=models))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    orders={a:{d:{} for d in signal.index} for a in arms};traces=[];choices=[]
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,s):1/cap for s in p6.get((d,side),[])[:cap]}
    models=json.loads((OUT/"fit.json").read_text())["models"]
    costs=frame.groupby("date").borrow_days.first()*.0835/365
    for seed in (native.SEEDS if len(arms)>1 else ()):
        dates,_,books,_=native.extract(seed,frame.set_index(prior.KEY)[["amount","short_ok"]])
        np.testing.assert_array_equal(dates,signal.index)
        group=rows(prior.STANDARD/("validation" if phase=="validation" else "history"),dates,books)
        needed={"EXPECTILE" if a!="HUBER" else "HUBER" for a in arms[1:]}
        values={}
        for side,cap in (("L",20),("S",10)):
            f=group[group.side.eq(side)].copy();name=f"s{seed}_{side}";item=models[name]
            x=design(f,item["scale"])
            for mode in sorted(needed):
                path=OUT/f"{name}_{mode}.pt";assert sha(path)==item["weights"][mode]
                net=nn.Linear(x.shape[1],1 if mode=="HUBER" else 3)
                net.load_state_dict(torch.load(path,weights_only=True)["net"])
                with torch.no_grad():
                    raw=net(x)
                    if mode=="HUBER":f["HUBER"]=raw[:,0].numpy()/100
                    else:f[["ADVERSE","MEAN","FAVORABLE"]]=ordered(raw).numpy()/100
            traces.append(f.assign(seed=seed))
            payoff=f.groupby("date")[[c for c in ("HUBER","MEAN","ADVERSE") if c in f]].sum().reindex(dates,fill_value=0.)/cap
            if side=="S":payoff=payoff.sub(f.groupby("date").size().reindex(dates,fill_value=0)*costs/cap,axis=0)
            values[side]=payoff
        for i,(day,(ls,ss)) in enumerate(zip(dates,books)):
            for a in arms[1:]:
                use=("MEAN","ADVERSE") if a=="DUAL" else (a,)
                w=float(np.mean([values["L"].at[day,k]>=values["S"].at[day,k] for k in use]))
                choices.extend(dict(date=day,seed=seed,arm=a,estimate=k,long=values["L"].at[day,k],short=values["S"].at[day,k],long_share=w) for k in use)
                target=orders[a][day]
                for names,sgn,cap,fraction in ((ls,1,20,w),(ss,-1,10,1-w)):
                    if fraction:
                        for n in names:target[sgn,n]=target.get((sgn,n),0.)+fraction/(3*cap)
    save(OUT/f"{phase}_stocks.parquet",lambda p:(pd.concat(traces) if traces else pd.DataFrame()).to_parquet(p,index=False))
    save(OUT/f"{phase}_choices.csv",lambda p:pd.DataFrame(choices).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=ROOT/"outputs/native_sleeves_v1/a001/source"
    inputs=[*(native.cache(s) for s in native.SEEDS),*(prior.TRAIN/n for n in ("weekly.parquet","labels.parquet","manifest.json")),
            *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("native_expectiles",attempt,Path(__file__),ROOT/"docs/research_20261203_native_expectiles_protocol.md",
                  [src/n for n in ("run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  inputs,{"preflight":["ready.json"],"train":["fit.json",*(f"s{s}_{side}_{m}.pt" for s in native.SEEDS for side in ("L","S") for m in ("HUBER","EXPECTILE"))],
                          "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="native_sleeves_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
