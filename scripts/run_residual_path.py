"""Train pairwise return rankings from ex-ante market-adjusted price histories."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT=study.ROOT
OUT=Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/dataset_v2"
TRAIN=DATA/"snapshots/BQ_F0_r2"
COST=ROOT/"outputs/cost_basis_v1/a001"
ARMS=("BASE","REV","MOM","PAIR","FUSION","SIDE")
SEEDS=(42,43)


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def residuals(wide):
    market=wide.mean(axis=1)
    m=wide.notna().mul(market,axis=0).where(wide.notna())
    def avg(w): return w.rolling(52,min_periods=26).mean()
    mr,sr=avg(m),avg(wide)
    var=avg(m*m)-mr*mr
    beta=((avg(wide*m)-sr*mr)/var.where(var>1.e-12)).clip(-1,4)
    alpha=sr-beta*mr
    shock=wide-alpha.shift()-beta.shift().mul(market,axis=0)
    return shock,beta


def panel(folder,days):
    t=pd.read_parquet(folder/"weekly.parquet",columns=["date","symbol","observed","ret1","amount_z20"],
                      filters=[("date","<=",pd.Timestamp(days.max()))])
    t=t.where(t.observed,other=np.nan,axis=0).dropna(subset=["date","symbol"])
    raw=t.pivot(index="date",columns="symbol",values="ret1").sort_index()
    raw=np.expm1(raw).clip(-.4,.4)
    shock,beta=residuals(raw)
    vals={"shock":shock,"recent4":shock.rolling(4,min_periods=2).sum()}
    for n in (13,26,52):
        window=shock.shift(4).rolling(n-4,min_periods=max(4,(n-4)//2))
        vals[f"mom{n}"]=window.sum()/(window.std().replace(0,np.nan)*np.sqrt(window.count()))
    vals.update(vol=shock.rolling(13,min_periods=7).std(),beta=beta,
                amount=t.pivot(index="date",columns="symbol",values="amount_z20"))
    index=t[t.date.isin(days)].set_index(["date","symbol"]).sort_index().index
    out={}
    for k,w in vals.items():
        v=w.where(raw.notna()).reindex(days)
        out[k]=(2*v.rank(axis=1,pct=True)-1).stack().rename_axis(["date","symbol"])
    f=pd.DataFrame(out).reindex(index).fillna(0.).astype("float32")
    return f,beta.reindex(days).stack().rename_axis(["date","symbol"])


def model():
    return nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))


def train_net(x,y,offsets,seed,epochs,path):
    torch.manual_seed(seed)
    net=model();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    trace=[]
    if path.exists():
        cp=torch.load(path,weights_only=True)
        net.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);torch.set_rng_state(cp["rng"]);trace=cp["trace"]
    for ep in range(len(trace)+1,epochs+1):
        pairs=[]
        for a,b in zip(offsets[:-1],offsets[1:]):
            count=int(b-a)
            if count<2: continue
            left=torch.randint(count,(128,))
            right=(left+torch.randint(1,count,(128,)))%count
            gap=y[a+left]-y[a+right]
            w=(gap.abs()/.03).clamp(max=3.)
            w=w/w.mean().clamp_min(1.e-12)
            pairs.append((left+a,right+a,gap.sign(),w))
        left,right,direction,weight=(torch.cat(items) for items in zip(*pairs))
        total=0.
        for ix in torch.randperm(len(left)).split(2048):
            z=net(x[left[ix]]).flatten()-net(x[right[ix]]).flatten()
            losses=nn.functional.softplus(-direction[ix]*z)*weight[ix]
            loss=losses.mean();assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            total+=losses.detach().sum().item()
        trace.append(total/len(left))
        save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),trace=trace),p))
        print(seed,ep,trace[-1],flush=True)
    return net


def preflight():
    rng=np.random.default_rng(4)
    m=rng.normal(0,.02,160)
    frame=pd.DataFrame({0:.5*m,1:m,2:1.5*m})
    shock,beta=residuals(frame)
    np.testing.assert_allclose(shock.iloc[60:].to_numpy(),0.,atol=1.e-12)
    np.testing.assert_allclose(beta.iloc[-1],[.5,1,1.5],atol=1.e-12)
    altered=frame.copy();altered.iloc[81:]=100.
    pd.testing.assert_frame_equal(shock.iloc[:81],residuals(altered)[0].iloc[:81])
    torch.manual_seed(1);x=torch.rand(40,8);y=torch.randn(40);bounds=np.arange(0,41,10)
    f=train_net(x,y,bounds,42,3,OUT/"smoke_full.pt")
    path=OUT/"smoke_resume.pt";train_net(x,y,bounds,42,1,path);r=train_net(x,y,bounds,42,3,path)
    assert all(torch.equal(v,r.state_dict()[k]) for k,v in f.state_dict().items())
    dump("ready.json",dict(causal=True,recovery=True,betas=True))


def train(seed):
    t=pd.read_parquet(TRAIN/"labels.parquet")
    good=(t.valid&t.decision_at.lt(t.entry_at)&t.entry_at.lt(t.exit_at)&t.label_available_at.ge(t.exit_at)
          &t.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai"))&np.isfinite(t.ret))
    y=np.expm1(t[good].set_index(["date","symbol"]).ret.sort_index())
    f,beta=panel(TRAIN,y.index.get_level_values("date").unique())
    market=y.groupby(level="date").transform("mean")
    y=y-beta.reindex(y.index).fillna(1.)*market
    ids=y.index.intersection(f.index).sort_values();x=f.loc[ids];y=y.loc[ids]
    bounds=np.r_[0,y.groupby(level="date",sort=True).size().cumsum().to_numpy()]
    assert x.shape[1]==8 and x.index.equals(y.index) and np.isfinite(y).all()
    train_net(torch.tensor(x.to_numpy()),torch.tensor(y.to_numpy("float32")),bounds,seed,8,OUT/f"net_{seed}.pt")
    dump(f"fit_{seed}.json",dict(rows=len(y),weeks=len(bounds)-1,digest=sha(OUT/f"net_{seed}.pt"),features=list(x)))
    if seed==43:
        dump("fit.json",dict(members=[json.loads((OUT/f"fit_{s}.json").read_text()) for s in SEEDS],epochs=8))


def tilted(names,n,sign,strength):
    v=1+.5*sign*strength.reindex(names).fillna(0.).to_numpy(float)
    return v/v.sum()*(len(names)/n)


def evaluate(phase):
    sig=study.calendar(phase);frame,schedule,rosters=study.phase_inputs(phase,sig)
    arms=study.phase_arms(OUT,phase,ARMS);groups=cost={}
    if len(arms)>1:
        params=json.loads((OUT/"fit.json").read_text())
        folder=DATA/"standard_v1/snapshots"/("validation" if phase=="validation" else "history")
        f,_=panel(folder,sig.index);x=torch.from_numpy(f.to_numpy())
        predictions=[]
        for seed,member in zip(SEEDS,params["members"]):
            path=OUT/f"net_{seed}.pt"
            assert sha(path)==member["digest"] and list(f)==member["features"]
            net=model().eval();net.load_state_dict(torch.load(path,weights_only=True)["net"])
            with torch.inference_mode():
                predictions.append(torch.cat([net(b).flatten() for b in x.split(4096)]).numpy())
        p=pd.Series(np.mean(predictions,axis=0),index=f.index)
        f["pair"]=2*p.groupby(level="date").rank(pct=True)-1
        groups={d:g.droplevel("date") for d,g in f.groupby(level="date")}
        if any(a in ("SIDE","FUSION") for a in arms):
            events=pd.read_parquet(COST/f"{phase}_events.parquet",columns=["date","arm","symbol","desired"],filters=[("arm","=","MODEL")])
            cost={d:g.set_index("symbol").desired for d,g in events.groupby("date")}
    empty=pd.DataFrame(columns=["shock","mom26","pair"],dtype=float)
    pairs=[]
    for arm in arms:
        orders={}
        for day,logit in sig.items():
            if pd.isna(logit):
                orders[day]={};continue
            side,n,sign=("long",20,1) if logit>0 else ("short",10,-1)
            names=rosters[day,side][:n]
            if arm=="BASE":
                w=np.ones(len(names))/n
            else:
                g=groups.get(day,empty)
                strength=-g.shock if arm=="REV" else (g.mom26 if arm=="MOM" else g.pair)
                w=tilted(names,n,sign,strength)
                if arm=="FUSION" or (arm=="SIDE" and sign<0):
                    c=cost[day].loc[names].to_numpy()
                    w=(w+c)*.5 if arm=="FUSION" else c
            orders[day]={(sign,s):v for s,v in zip(names,w)}
        pairs.append(study.ledger(OUT,phase,arm,frame,schedule,orders))
    study.finish(OUT,phase,arms,pairs)


def publish(attempt):
    src=COST/"source"
    deps=[src/"rank_risk_parent.py",src/"run_cross_rank_expert.py"]
    inputs=[TRAIN/"labels.parquet",TRAIN/"weekly.parquet",TRAIN/"manifest.json",COST/"complete.json"]
    for phase,folder in (("validation","validation"),("test","history")):
        inputs.extend([DATA/"standard_v1/snapshots"/folder/"weekly.parquet",COST/f"{phase}_events.parquet"])
    study.publish("residual_path",attempt,Path(__file__),ROOT/"docs/research_20261202_residual_path_protocol.md",deps,inputs,
                  {"preflight":["ready.json"],"seed42":["net_42.pt","fit_42.json"],"seed43":["net_43.pt","fit_43.json","fit.json"],
                   "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="cost_basis_a001_history")


if __name__=="__main__":
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"seed42":lambda:train(42),"seed43":lambda:train(43),
          "validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
