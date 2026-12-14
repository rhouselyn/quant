"""Trade independent stock experts at matched one- and four-period forecasting horizons."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_native_policy_trees as trees
import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ARMS=("H1_REPLACE","H4_REPLACE","H1_LADDER","H4_LADDER")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def four_period(log_returns,schedule):
    future=sum(log_returns.shift(-j) for j in range(4))
    valid=pd.Series(True,index=schedule.index)
    for j in range(3):
        valid &= schedule.exit_at.shift(-j).eq(schedule.entry_at.shift(-j-1))
    return np.expm1(future.where(valid,axis=0))


def matrix(x,scale):
    z=np.nan_to_num(np.clip((x-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.column_stack([z,np.maximum(z,0)]),dtype=torch.float32)


def fit(x,y,path,steps):
    torch.manual_seed(42)
    net=nn.Linear(x.shape[1],2);opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01);start=0
    if path.exists():
        cp=torch.load(path,weights_only=True);net.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for i in range(start+1,steps+1):
        loss=F.huber_loss(net(x),y,delta=2.)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if i%50==0 or i==steps:save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=i,loss=loss.item()),p))
    return net


def preflight():
    d=pd.date_range("2010-01-01",periods=12,freq="W-FRI")
    s=pd.DataFrame(dict(entry_at=d+pd.Timedelta(days=3),exit_at=d+pd.Timedelta(days=10)),index=d)
    r=pd.DataFrame(dict(x=np.log1p(np.arange(12)/100)),index=d)
    v=four_period(r,s)
    np.testing.assert_allclose(v.iloc[2,0],np.prod(1+np.arange(2,6)/100)-1)
    changed=r.copy();changed.iloc[6:]=1.
    pd.testing.assert_frame_equal(v.iloc[:3],four_period(changed,s).iloc[:3])
    s.loc[d[4],"entry_at"]+=pd.Timedelta(days=1)
    assert np.isnan(four_period(r,s).iloc[2,0])
    x=torch.ones((32,4));y=torch.ones((32,2))
    full=fit(x,y,OUT/"smoke.pt",11);stop=OUT/"restart.pt"
    fit(x,y,stop,3);resumed=fit(x,y,stop,11)
    assert all(torch.equal(a,b) for a,b in zip(full.parameters(),resumed.parameters()))
    dump("ready.json",dict(horizon=True,continuity=True,restart=True))


def train():
    labels=pd.read_parquet(prior.TRAIN/"labels.parquet")
    complete=labels[["date","entry_at","exit_at"]].dropna().drop_duplicates().set_index("date").sort_index()
    assert complete.index.is_unique
    valid=(labels.valid & np.isfinite(labels.ret) & labels.decision_at.lt(labels.entry_at) & labels.entry_at.lt(labels.exit_at)
           & labels.exit_at.le(labels.label_available_at) & labels.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    label=labels[valid].set_index(prior.KEY).ret
    levels=label.unstack().reindex(complete.index)
    four=four_period(levels,complete).stack()
    single=np.expm1(label)
    raw=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    raw=raw[raw.date.lt("2018")].set_index(prior.KEY)
    raw["amount"]=raw.amount.where(raw.observed);raw["short_ok"]=True
    covered=set(four.index.get_level_values(0).unique())
    trained={}
    for seed in native.SEEDS:
        dates,_,books,one=native.extract(seed,raw,single)
        target=[]
        for day,(ls,ss) in zip(dates,books):
            r=four.xs(day) if day in covered else pd.Series(dtype=float)
            l,s=r.reindex(ls),r.reindex(ss)
            target.append([l.fillna(0).sum()/20,-s.fillna(0).sum()/10] if l.notna().sum()>=16 and s.notna().sum()>=8 else [np.nan,np.nan])
        four_y=np.array(target);ok=np.isfinite(four_y).all(1)&np.isfinite(one).all(1)
        x=trees.features(prior.TRAIN,dates,books)[ok]
        lo,med,hi=np.nanpercentile(x,[25,50,75],axis=0)
        scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
        features=matrix(x,scale)
        item=dict(scale=scale,rows=int(ok.sum()),first=str(dates[ok][0]),last=str(dates[ok][-1]),weights={})
        assert item["rows"]>600 and torch.isfinite(features).all()
        for h,y in ((1,one),(4,four_y)):
            path=OUT/f"s{seed}_h{h}.pt"
            fit(features,torch.tensor(y[ok]*100/h,dtype=torch.float32),path,200)
            item["weights"][str(h)]=sha(path)
        trained[str(seed)]=item
        print("trained",seed,item["rows"],flush=True)
    dump("fit.json",dict(members=trained,steps=200,matched=True))


def current_pools(seed,dates,context):
    with np.load(native.cache(seed),allow_pickle=False) as cp:
        ii=pd.DatetimeIndex(cp["dates"]).get_indexer(dates)
        assert (ii>=0).all()
        known=cp["available"][ii]&np.isfinite(cp["score"][ii]);symbols=pd.Index(cp["symbols"])
    result=[]
    for day,available in zip(dates,known):
        row=context.xs(day).reindex(symbols)
        liquid=row.amount.where(available&row.amount.gt(0)).rank(pct=True).gt(.6)
        result.append((set(symbols[available]),set(symbols[available&liquid&row.short_ok.fillna(False)])))
    return result


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    orders={k:{d:{} for d in signal.index} for k in arms}
    for day,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((day,side),[])[:cap]}
    members=json.loads((OUT/"fit.json").read_text())["members"];records=[]
    ctx=frame.set_index(prior.KEY)[["amount","short_ok"]]
    for seed in (native.SEEDS if len(arms)>1 else ()):
        d,_,books,_=native.extract(seed,ctx);np.testing.assert_array_equal(d,signal.index)
        pools=current_pools(seed,d,ctx)
        model=members[str(seed)]
        feats=matrix(trees.features(prior.STANDARD/("validation" if phase=="validation" else "history"),d,books),model["scale"])
        for h in (1,4):
            relevant=[k for k in arms if k.startswith(f"H{h}_")]
            if not relevant:continue
            path=OUT/f"s{seed}_h{h}.pt";assert sha(path)==model["weights"][str(h)]
            net=nn.Linear(feats.shape[1],2);net.load_state_dict(torch.load(path,weights_only=True)["net"])
            with torch.no_grad():values=net(feats).numpy()*h/100
            cohorts=[]
            for i,(day,(ls,ss)) in enumerate(zip(d,books)):
                l=values[i,0]*len(ls)/20;s=(values[i,1]-.0835*7*h/365)*len(ss)/10
                long=l>=s;cohorts.append((1,20,ls) if long else (-1,10,ss))
                records.append(dict(date=day,seed=seed,h=h,long=l,short=s,choose_long=bool(long)))
                for k in relevant:
                    horizon=4 if k.endswith("LADDER") else 1
                    target=orders[k][day]
                    for sign,cap,names in cohorts[-horizon:]:
                        allowed=pools[i][0 if sign>0 else 1]
                        for n in names:
                            if n in allowed:
                                target[sign,n]=target.get((sign,n),0.)+1/(3*horizon*cap)
    save(OUT/f"{phase}_choices.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=ROOT/"outputs/native_policy_trees_v1/a001/source"
    files=[*(native.cache(s) for s in native.SEEDS),*(prior.TRAIN/n for n in ("weekly.parquet","labels.parquet","manifest.json")),
           *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("native_holding_horizon",attempt,Path(__file__),ROOT/"docs/research_20261203_native_holding_horizon_protocol.md",
                  [src/n for n in ("run_native_policy_trees.py","run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["ready.json"],"train":["fit.json",*(f"s{s}_h{h}.pt" for s in native.SEEDS for h in (1,4))],
                         "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="native_policy_trees_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
