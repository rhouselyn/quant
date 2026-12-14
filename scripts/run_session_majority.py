"""Predict how often a native long book beats a native short book during a holding week."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_native_sleeves as native
import run_native_twins as twins
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
ARMS=("BIN_COUNT","OVER_COUNT","OVER_MONEY")
HINDSIGHT=("ORACLE_COUNT","ORACLE_MONEY")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def tape(start,end,names):
    f=pd.read_parquet(DAILY,columns=["date","symbol","open","volume"],filters=[("date",">=",pd.Timestamp(start)),
                                                                           ("date","<=",pd.Timestamp(end))])
    vol=f.pivot(index="date",columns="symbol",values="volume").reindex(columns=names)
    vol=vol.loc[vol.sum(1)>0]
    op=f.pivot(index="date",columns="symbol",values="open").reindex(index=vol.index,columns=names)
    op=op.where(vol.gt(0)&op.gt(0))
    return op.index,(op/op.shift()-1).to_numpy()


def path(ret,ids):
    out=[];valid=np.ones(len(ret),bool)
    for indexes,cap,sgn in ((ids[:40],40,1),(ids[40:],10,-1)):
        ix=indexes[indexes>=0]
        r=ret[:,ix]
        if not len(ix):valid[:]=False
        valid &= np.isfinite(r).sum(1)>=.8*len(ix)
        out.append(sgn*np.nansum(r,axis=1)/cap*100)
    return np.column_stack(out),valid


def features(v,ok,end):
    result=[]
    for h in (5,20,60):
        sl=slice(max(0,end-h+1),end+1)
        a=v[sl][ok[sl]]
        if len(a)<.6*h:
            result.extend([np.nan]*6)
            continue
        g=a[:,0]-a[:,1]
        result.extend([(g>0).mean(),g.clip(min=0).mean(),(-g).clip(min=0).mean(),*a.mean(0),g.std()])
    return result


def make_x(raw,scale):
    z=np.nan_to_num(np.clip((raw-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.column_stack([z,np.maximum(z,0)]),dtype=torch.float32)


def bb_log(k,n,p,c):
    a,b=p*c,(1-p)*c
    return (torch.lgamma(n+1)-torch.lgamma(k+1)-torch.lgamma(n-k+1)+torch.lgamma(k+a)+torch.lgamma(n-k+b)
            -torch.lgamma(n+c)+torch.lgamma(c)-torch.lgamma(a)-torch.lgamma(b))


def parts(raw):
    return raw[:,0].sigmoid().clamp(1e-5,1-1e-5),F.softplus(raw[:,1])+1e-4,F.softplus(raw[:,2])+1e-4,F.softplus(raw[:,3])+1e-3


def fit(x,y,w,mode,pth,steps):
    torch.manual_seed(42);net=nn.Linear(x.shape[1],4)
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01);start=0
    if pth.exists():
        cp=torch.load(pth,weights_only=True);net.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for step in range(start+1,steps+1):
        raw=net(x);prob,up,down,c=parts(raw);k,u,d=y.T;n=torch.full_like(k,5.)
        count=F.binary_cross_entropy_with_logits(raw[:,0],k/5,reduction="none") if mode=="BIN" else -bb_log(k,n,prob,c)/5
        err=(w*(count+(k*up.log()+u/up+(5-k)*down.log()+d/down)/5)).mean()
        assert torch.isfinite(err)
        opt.zero_grad();err.backward();opt.step()
        if step%50==0 or step==steps:
            save(pth,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=step,loss=err.item()),p))
    return net


def preflight():
    k=torch.arange(6,dtype=torch.float64);n=torch.full_like(k,5.)
    mass=bb_log(k,n,k*0+.57,k*0+2.2).exp()
    torch.testing.assert_close(mass.sum(),k.new_tensor(1.));torch.testing.assert_close(k@mass,k.new_tensor(2.85))
    g=np.array([2.,2.,1.,-4.,-3.])
    assert np.sum(g>0)==3 and np.isclose((g>0).sum()*g[g>0].mean()+(g<0).sum()*g[g<0].mean(),g.sum()) and g.sum()<0
    a=np.tile([.5,-.2],(80,1));b=a.copy();b[70:]*=4
    np.testing.assert_array_equal(features(a,np.ones(80,bool),65),features(b,np.ones(80,bool),65))
    x=torch.ones(12,4);y=torch.tensor([[3.,2.,1.]]*12);w=torch.ones(12)
    for mode in ("BIN","OVER"):
        aa=fit(x,y,w,mode,OUT/(mode+"_smoke.pt"),8);p=OUT/(mode+"_restart.pt")
        fit(x,y,w,mode,p,3);bb=fit(x,y,w,mode,p,8)
        assert all(torch.equal(i,j) for i,j in zip(aa.parameters(),bb.parameters()))
    dump("ready.json",dict(overdispersion=True,magnitude_identity=True,prefix=True,resume=True))


def train():
    f=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    f=f[f.date.lt("2018")].set_index(prior.KEY);f["amount"]=f.amount.where(f.observed);f["short_ok"]=True
    days,names,_,ids=twins.roster(f)
    dates,r=tape(days[0]-pd.Timedelta(days=160),"2017-12-31",names)
    rows=[];target=[];groups=[];exits=[]
    for day,selected in zip(days,ids):
        if (selected[:40]>=0).sum()<32 or (selected[40:]>=0).sum()<8:continue
        i=dates.get_indexer([day],method="pad")[0]
        if i<60 or i+6>=len(dates):continue
        v,ok=path(r[i-60:i+11],selected)
        for h in range(5):
            if i+h+6>=len(dates) or not ok[62+h:67+h].all():continue
            raw=features(v,ok,60+h);g=np.diff(v[62+h:67+h],axis=1).ravel()*-1
            if len(g)!=5 or not np.isfinite(raw).any():continue
            rows.append(raw);target.append([(g>0).sum(),g.clip(min=0).sum(),(-g).clip(min=0).sum()])
            groups.append(day);exits.append(dates[i+h+6])
    a=np.asarray(rows);lo,med,hi=np.nanpercentile(a,[25,50,75],axis=0)
    scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
    assert len(groups)>2000 and max(exits)<pd.Timestamp("2018") and np.isfinite(med).all()
    freq=pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy();weight=1/freq
    x=make_x(a,scale);y=torch.tensor(target,dtype=torch.float32);w=torch.tensor(weight/weight.mean(),dtype=torch.float32)
    files={}
    for mode in ("BIN","OVER"):
        p=OUT/(mode+".pt");fit(x,y,w,mode,p,200);files[mode]=sha(p)
    dump("fit.json",dict(scale=scale,models=files,weeks=len(set(groups)),anchors=len(groups),last_exit=str(max(exits).date())))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS,*HINDSIGHT] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    orders={a:{} for a in arms};records=[]
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        fitstate=json.loads((OUT/"fit.json").read_text())
        days,names,_,ids=twins.roster(frame.set_index(prior.KEY)[["amount","short_ok"]])
        np.testing.assert_array_equal(days,signal.index)
        sche=schedule.set_index("date")
        def civil(ts):return pd.Timestamp(ts).date()
        last=civil(sche.exit_at.max()) if phase=="validation" else days.max().date()
        dates,r=tape(days[0]-pd.Timedelta(days=170),last,names)
        f=[];truth=[]
        frames={d:g.set_index("symbol") for d,g in frame.groupby("date")}
        for i,d in enumerate(days):
            end=dates.get_indexer([d],method="pad")[0];start=end-60;assert start>=0
            en=dates.get_loc(pd.Timestamp(civil(sche.entry_at[d]))) if phase=="validation" else end
            ex=dates.get_loc(pd.Timestamp(civil(sche.exit_at[d]))) if phase=="validation" else end
            a,ok=path(r[start:ex+1],ids[i])
            f.append(features(a,ok,end-start))
            if phase=="validation":
                future=slice(en-start+1,ex-start+1);g=a[future][ok[future]]
                delta=g[:,0]-g[:,1];truth.append(((delta>0).sum(),(delta<0).sum(),len(delta)))
        x=make_x(np.asarray(f),fitstate["scale"]);pred={}
        for mode in {v.split("_")[0] for v in arms if v in ARMS}:
            p=OUT/(mode+".pt");assert sha(p)==fitstate["models"][mode]
            net=nn.Linear(x.shape[1],4);net.load_state_dict(torch.load(p,weights_only=True)["net"])
            with torch.no_grad():pred[mode]=[v.numpy() for v in parts(net(x))]
        for i,d in enumerate(days):
            ls,ss=[names[v[v>=0]].tolist() for v in np.split(ids[i],[40])]
            g=frames[d];borrow=g.borrow_days.iloc[0]*.0835/365
            for a in arms[1:]:
                rec=dict(date=d,arm=a)
                if a=="ORACLE_COUNT":
                    k,down,n=truth[i];w=k>=down;rec.update(positive=int(k),negative=int(down),days=n)
                elif a=="ORACLE_MONEY":
                    l=g.reindex(ls);sh=g.reindex(ss)
                    u=l.long_r.where(l.long_entry).fillna(0).sum()/40
                    v=-(sh.short_r.fillna(0)+borrow).where(sh.short_entry).fillna(0).sum()/10
                    w=u>=v;rec.update(long_cash=u,short_cash=v)
                else:
                    mode=a.split("_")[0];prob,up,down,c=[v[i] for v in pred[mode]]
                    gap=5*(prob*up-(1-prob)*down)/100+borrow
                    w=prob>=.5 if a.endswith("COUNT") else gap>=0
                    rec.update(prob=prob,up_pct=up,down_pct=down,concentration=c if mode=="OVER" else np.nan,net_gap=gap)
                w=bool(ls and (not ss or w))
                roster,sgn,cap=(ls,1,40) if w else (ss,-1,10)
                orders[a][d]={(sgn,n):1/cap for n in roster};records.append(dict(**rec,go_long=w))
    save(OUT/f"{phase}_payoffs.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src=ROOT/"outputs/native_twins_v1/a001/source"
    files=[DAILY,prior.TRAIN/"weekly.parquet",*(native.cache(s) for s in native.SEEDS)]
    deps=[src/n for n in ("run_native_twins.py","run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("session_majority",attempt,Path(__file__),ROOT/"docs/research_20261203_session_majority_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json","BIN.pt","OVER.pt"],
                              "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="native_twins_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
