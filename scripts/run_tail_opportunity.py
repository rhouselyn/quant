"""Separate extreme-opportunity probability, its direction, and its excess magnitude."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
COLS=["ret1","ret5","ret20","vol20"]
ARMS=("MIX","RATE","BODY")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def factors(f,days,books):
    obs=f[f.observed].set_index(prior.KEY)[COLS].replace([np.inf,-np.inf],np.nan)
    groups={d:g.droplevel(0) for d,g in obs.groupby(level=0)}
    raw=[]
    for d,(l,s) in zip(days,books):
        g=groups.get(d,obs.iloc[:0].droplevel(0));row=[]
        for v in (g.reindex(l),g.reindex(s),g):
            one=v.ret1.dropna()
            row.extend([*v.mean(),one.std(ddof=0),(one>np.log1p(.1)).mean(),(one<np.log1p(-.1)).mean()])
        raw.append(row)
    return np.array(raw)


def design(raw,scale):
    z=np.nan_to_num(np.clip((raw-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.column_stack([z,np.maximum(z,0)]),dtype=torch.float32)


def heads(model,x):
    a,b,c,d,e=model(x).T
    return a,b,c.tanh(),F.softplus(d)+.01,F.softplus(e)+.01


def mix(p,q,m,up,down):
    return (1-p)*m+p*((2*q-1)+q*up-(1-q)*down)


def fit(x,y,seed,path,n):
    torch.manual_seed(seed);model=nn.Linear(x.shape[1],5);opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01);start=0
    if path.exists():
        cp=torch.load(path,weights_only=True);model.load_state_dict(cp["model"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    pos=y>1;neg=y< -1;tail=pos|neg
    assert pos.any() and neg.any() and (~tail).any()
    for step in range(start+1,n+1):
        a,b,m,up,dn=heads(model,x)
        loss=(F.binary_cross_entropy_with_logits(a,tail.float())+F.binary_cross_entropy_with_logits(b[tail],pos[tail].float())
              +F.mse_loss(m[~tail],y[~tail])+(up[pos].log()+(y[pos]-1)/up[pos]).mean()
              +(dn[neg].log()+(-y[neg]-1)/dn[neg]).mean())
        assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==n:save(path,lambda p:torch.save(dict(step=step,opt=opt.state_dict(),model=model.state_dict()),p))
    return model


def preflight():
    y=np.array([-2.4,-1.7,-.3,.45,1.3,3.])
    extreme=abs(y)>1;positive=y>1;negative=y< -1
    value=mix(extreme.mean(),positive[extreme].mean(),y[~extreme].mean(),y[positive].mean()-1,-y[negative].mean()-1)
    np.testing.assert_allclose(value,y.mean(),atol=1e-12)
    x=torch.arange(len(y)*3,dtype=torch.float32).reshape(-1,3)/10;t=torch.tensor(y,dtype=torch.float32)
    a=fit(x,t,42,OUT/"smoke.pt",7);p=OUT/"restart.pt";fit(x,t,42,p,3);b=fit(x,t,42,p,7)
    assert all(torch.equal(i,j) for i,j in zip(a.parameters(),b.parameters()))
    dump("ready.json",dict(expectation_identity=True,optimizer_resume=True))


def train():
    f=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed",*COLS]);f=f[f.date.lt("2018")]
    c=f.set_index(prior.KEY)[["amount","observed"]].copy();c["amount"]=c.amount.where(c.observed);c["short_ok"]=True
    l=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=l.valid & np.isfinite(l.ret) & (l.decision_at<l.entry_at) & (l.entry_at<l.exit_at) & (l.exit_at<=l.label_available_at) & (l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    label=np.expm1(l[ok].set_index(prior.KEY).ret)
    models={}
    for seed in native.SEEDS:
        days,_,books,returns=native.extract(seed,c,label);valid=np.isfinite(returns).all(1)
        raw=factors(f,days,books)[valid];gap=100*(returns[valid,0]-returns[valid,1]);u=float(np.quantile(abs(gap),.9))
        lo,med,hi=np.nanpercentile(raw,[25,50,75],axis=0);assert np.isfinite(med).all() and valid.sum()>600
        scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-7).tolist())
        pt=OUT/f"model_{seed}.pt";fit(design(raw,scale),torch.tensor(gap/u,dtype=torch.float32),seed,pt,200)
        models[str(seed)]=dict(threshold=u,base=float((abs(gap)>u).mean()),scale=scale,head=sha(pt),
                               weeks=len(gap),upper=int((gap>u).sum()),lower=int((gap< -u).sum()))
    dump("fit.json",dict(models=models,last_label=str(l.loc[ok,"label_available_at"].max())))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*ARMS,"SIZE_ORACLE"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal);plans={a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        dd=prior.STANDARD/("validation" if phase=="validation" else "history")
        f=pd.read_parquet(dd/"weekly.parquet",columns=[*prior.KEY,"observed",*COLS])
        ctx=frame.set_index(prior.KEY)[["amount","short_ok"]];models=json.loads((OUT/"fit.json").read_text())["models"]
        frames={d:g.set_index("symbol") for d,g in frame.groupby("date")}
        merged={a:{d:{} for d in signal.index} for a in arms[1:]};logs=[];scores=[]
        for seed in native.SEEDS:
            days,_,books,_=native.extract(seed,ctx);np.testing.assert_array_equal(days,signal.index)
            m=models[str(seed)];u=m["threshold"];x=design(factors(f,days,books),m["scale"]);path=OUT/f"model_{seed}.pt"
            assert sha(path)==m["head"];model=nn.Linear(x.shape[1],5);model.load_state_dict(torch.load(path,weights_only=True)["model"])
            with torch.no_grad():
                a,b,body,up,down=heads(model,x);p,q=a.sigmoid().numpy(),b.sigmoid().numpy()
                body,up,down=[v.numpy() for v in (body,up,down)]
            realized=[]
            for i,(d,(ls,ss)) in enumerate(zip(days,books)):
                g=frames[d];carry=g.borrow_days.iloc[0]*.0835/365*len(ss)/10
                truth=np.nan
                if phase=="validation":
                    l,s=g.reindex(ls),g.reindex(ss)
                    truth=100*(l.long_r.where(l.long_entry).fillna(0).sum()/20+s.short_r.where(s.short_entry).fillna(0).sum()/10)
                    realized.append(truth)
                for k in arms[1:]:
                    rate={"MIX":p[i],"RATE":m["base"],"BODY":0.,"SIZE_ORACLE":float(abs(truth)>u)}[k]
                    value=float(u*mix(rate,q[i],body[i],up[i],down[i]));go=bool(ls and (not ss or value/100+carry>=0))
                    names,wt=(ls,1/60) if go else (ss,-1/30);acc=merged[k][d]
                    for n in names:acc[n]=acc.get(n,0.)+wt
                    logs.append(dict(date=d,seed=seed,arm=k,p=p[i],used_rate=rate,q=q[i],body_pct=u*body[i],upper_excess_pct=u*up[i],
                                     lower_excess_pct=u*down[i],threshold=u,forecast_pct=value,actual_pct=truth,carry=carry,long_action=go))
            if realized:
                y=np.array(realized);event=abs(y)>u
                scores.append(dict(seed=seed,weeks=len(y),events=int(event.sum()),event_auc=float(roc_auc_score(event,p)) if event.any() and not event.all() else None,
                                   brier=float(np.mean((p-event)**2)),constant_brier=float(np.mean((m["base"]-event)**2)),
                                   tail_sign_hit=float(((q[event]>=.5)==(y[event]>0)).mean()) if event.any() else None))
        for a,weekly in merged.items():
            plans[a]={d:{(1 if v>0 else -1,n):abs(v) for n,v in ns.items() if abs(v)>1e-12} for d,ns in weekly.items()}
        save(OUT/f"{phase}_forecasts.parquet",lambda path:pd.DataFrame(logs).to_parquet(path,index=False))
        if scores:dump("validation_calibration.json",scores)
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    parent=ROOT/"outputs/native_sleeves_v1/a001";src=parent/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[Path(p) for p in json.loads((parent/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([prior.STANDARD/ph/"weekly.parquet" for ph in ("validation","history")])
    study.publish("tail_opportunity",attempt,Path(__file__),ROOT/"docs/research_20261203_tail_opportunity_protocol.md",deps,files,
                  {"preflight":["ready.json"],"train":["fit.json",*[f"model_{s}.pt" for s in native.SEEDS]],
                   "validation":["selection.json","validation_calibration.json"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite=["direction_opportunity_a001_history","native_sleeves_a001_history"])


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
