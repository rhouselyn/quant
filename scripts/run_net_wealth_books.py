"""Fit stock-level and side-allocation networks through fee-adjusted portfolio wealth."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_characteristic_books as characteristic
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import FEATURES, save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
KINDS = ("GROWTH","TAIL")
CAPS = (20,10)
WIDTH = 12
ROUTES = tuple(k+"_"+m for k in KINDS for m in ("SOFT","HARD"))
PURE = tuple(s+"_"+k for s in ("L","S") for k in KINDS)


def dump(name,item):
    save(OUT/name,lambda p:p.write_text(json.dumps(item,indent=2,allow_nan=False),encoding="utf8"))


def stock_net():
    return nn.Sequential(nn.Linear(len(FEATURES),24),nn.SiLU(),nn.Linear(24,1))


def soft_top(score, mask, cap):
    n = mask.sum(-1,keepdim=True)
    # Obtain the threshold numerically. Its implicit derivative keeps allocated mass fixed.
    with torch.no_grad():
        lo = score.amin(-1,keepdim=True)-5
        hi = score.amax(-1,keepdim=True)+5
        for _ in range(30):
            t = (lo+hi)/2
            above = (((score-t)/.1).sigmoid()*mask).sum(-1,keepdim=True)>cap
            lo,hi = torch.where(above,t,lo),torch.where(above,hi,t)
        center = (lo+hi)/2
        prob = ((score-center)/.1).sigmoid()
        deriv = (prob*(1-prob)*mask).detach()
    center = center + (deriv*(score-score.detach())).sum(-1,keepdim=True)/deriv.sum(-1,keepdim=True).clamp_min(1e-16)
    return torch.where(n>cap,((score-center)/.1).sigmoid()*mask,mask.to(score.dtype))/cap


def hard_top(score,mask,cap):
    idx = score.masked_fill(~mask,-torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:cap]
    weights = torch.zeros_like(score).scatter_(-1,idx,1/cap)
    return weights*mask


def wealth(weights,r,days,kind):
    # weights[time, side, stock] is positive face value on each side.
    prev=torch.zeros_like(weights[0])
    path=[]
    for w,ret,day in zip(weights,r,days):
        turnover=(w-prev).abs().sum()
        gross=((w[0]-w[1])*ret).sum()
        net=gross-.001*turnover-w[1].sum()*.0835*day/365
        path.append(net)
        prev=w*(1+ret)/(1+net)
    path=torch.stack(path)
    assert torch.isfinite(path).all() and path.min()>-1
    loss=-torch.log1p(path).mean()
    if kind=="TAIL":
        loss=loss+.25*(-path).clamp_min(0).topk(2).values.mean()
    return loss*100


def arrays(directory,dates, frame=None, cutoff=None):
    f=prior.stock_ranks(directory,dates)
    raw=pd.read_parquet(directory/"weekly.parquet",columns=prior.KEY+["amount","observed"])
    raw=raw[raw.date.isin(dates)].set_index(prior.KEY)
    syms=pd.Index(sorted(raw.index.get_level_values(1).unique()))
    key=pd.MultiIndex.from_product([dates,syms],names=prior.KEY)
    shape=(len(dates),len(syms))
    x=torch.from_numpy(f.reindex(key,fill_value=0).to_numpy("float32").reshape(*shape,-1))
    ok=raw.observed.reindex(key,fill_value=False)
    amount=raw.amount if frame is None else frame.set_index(prior.KEY).amount
    a=amount.reindex(key).where(ok & amount.reindex(key).gt(0))
    short=a.groupby(level=0).rank(pct=True).gt(.6)
    if frame is not None:
        short &= frame.set_index(prior.KEY).short_ok.reindex(key,fill_value=False)
    masks=torch.from_numpy(np.stack([ok.to_numpy().reshape(shape),short.to_numpy().reshape(shape)],axis=1))
    market=pd.read_csv(directory/"market_features.csv",parse_dates=["date"]).set_index("date").loc[dates]
    if cutoff is None:
        return x,masks,syms,market
    labels=pd.read_parquet(directory/"labels.parquet")
    eligible=(labels.valid & np.isfinite(labels.ret) & labels.decision_at.lt(labels.entry_at) & labels.entry_at.lt(labels.exit_at)
              & labels.exit_at.le(labels.label_available_at) & labels.label_available_at.lt(cutoff))
    observed=np.expm1(labels[eligible].set_index(prior.KEY).ret).reindex(key)
    r=torch.from_numpy(observed.fillna(0).to_numpy("float32").reshape(shape))
    return x,masks,syms,market,r,int((ok & observed.isna()).sum())


def training(stage):
    boundary=pd.Timestamp("2012-01-01" if stage=="stocks" else "2018-01-01",tz="Asia/Shanghai")
    cal=pd.read_parquet(prior.TRAIN/"sessions.parquet").dropna(subset=["decision_at","entry_at","exit_at"])
    cal=cal[cal.exit_at.lt(boundary) & cal.entry_at.gt(cal.decision_at) & cal.exit_at.gt(cal.entry_at)].sort_values("date")
    if stage=="router":
        cal=cal[cal.decision_at.ge(pd.Timestamp("2012-01-01",tz="Asia/Shanghai"))]
    dates=pd.DatetimeIndex(cal.date)
    x,mask,_,market,r,missing=arrays(prior.TRAIN,dates,cutoff=boundary)
    days=torch.tensor((cal.exit_at-cal.entry_at).dt.total_seconds().to_numpy()/86400,dtype=torch.float32)
    starts=[i for i in range(len(cal)-WIDTH+1)
            if np.array_equal(cal.exit_at.iloc[i:i+WIDTH-1].to_numpy(),cal.entry_at.iloc[i+1:i+WIDTH].to_numpy())]
    assert len(starts)>150
    return dates,x,mask,market,r,days,starts,missing


def fit(model,path,starts,objective,steps=200):
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    t=0
    if path.exists():
        cp=torch.load(path,weights_only=True)
        model.load_state_dict(cp["model"]);opt.load_state_dict(cp["opt"]);t=cp["step"]
    sample=np.random.default_rng(42).choice(starts,steps)
    for i in range(t,steps):
        start=sample[i]
        loss=objective(model,slice(start,start+WIDTH))
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if (i+1)%50==0 or i+1==steps:
            save(path,lambda p:torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),step=i+1,loss=loss.item()),p))
    return model


def preflight():
    s=torch.tensor([[-.2,-.1,.0,.1,.2]],dtype=torch.float64,requires_grad=True)
    mask=torch.ones_like(s,dtype=torch.bool)
    val=torch.tensor([[.4,-.3,.2,.1,.3]],dtype=s.dtype)
    w=soft_top(s,mask,2)
    assert abs(w.sum().item()-1)<1e-7 and w.max()<=.5
    grad=torch.autograd.grad((w*val).sum(),s)[0]
    for i in range(5):
        eps=torch.zeros_like(s);eps[0,i]=1e-4
        numeric=((soft_top(s+eps,mask,2)-soft_top(s-eps,mask,2))*val).sum()/2e-4
        assert abs(numeric.item()-grad[0,i].item())<3e-4
    assert soft_top(s,~mask,2).sum()==0 and soft_top(s,mask,8).sum()==5/8
    assert hard_top(torch.zeros_like(s),mask,2).tolist()==[[.5,.5,0.,0.,0.]]
    def fixture(net,sl):
        return (net(torch.ones(1,2))-sl.start/100).square().mean()
    def tiny():
        torch.manual_seed(42)
        return nn.Linear(2,1)
    # Use the same fixed sequence prefix as production even if interrupted.
    full=fit(tiny(),OUT/"smoke.pt",list(range(10)),fixture,10)
    path=OUT/"resume.pt";fit(tiny(),path,list(range(10)),fixture,5)
    restored=fit(tiny(),path,list(range(10)),fixture,10)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in full.state_dict().items())
    dump("ready.json",dict(implicit_gradient=True, empty_and_sparse=True, restart_equivalent=True))


def stocks():
    dates,x,mask,_,r,days,starts,missing=training("stocks")
    result={}
    for kind in KINDS:
        for j,cap in enumerate(CAPS):
            def objective(net,sl):
                w=soft_top(net(x[sl]).squeeze(-1),mask[sl,j],cap)
                zero=torch.zeros_like(w)
                return wealth(torch.stack((w,zero) if j==0 else (zero,w),dim=1),r[sl],days[sl],kind)
            torch.manual_seed(42)
            path=OUT/f"{kind}_{j}.pt"
            fit(stock_net(),path,starts,objective)
            result[path.name]=sha(path)
            print(kind,j,"200 steps",flush=True)
    dump("stocks.json",dict(files=result,weeks=len(dates),windows=len(starts),missing=missing,first=str(dates[0]),last=str(dates[-1])))


def portfolios(kind,x,masks):
    manifest=json.loads((OUT/"stocks.json").read_text())["files"]
    parts=[]
    with torch.no_grad():
        for j,cap in enumerate(CAPS):
            path=OUT/f"{kind}_{j}.pt"
            assert sha(path)==manifest[path.name]
            net=stock_net();net.load_state_dict(torch.load(path,weights_only=True)["model"])
            split=[hard_top(net(x[i:i+32]).squeeze(-1),masks[i:i+32,j],cap) for i in range(0,len(x),32)]
            parts.append(torch.cat(split))
    return torch.stack(parts,dim=1)


def market_matrix(f,scaling):
    z=np.clip((f.to_numpy(float)-scaling["center"])/scaling["scale"],-5,5)
    z=np.nan_to_num(z)
    return torch.tensor(np.column_stack([z,np.maximum(z,0)]),dtype=torch.float32)


def router():
    dates,x,mask,market,r,days,starts,missing=training("router")
    lo,med,hi=np.nanpercentile(market,[25,50,75],axis=0)
    scale=dict(center=med.tolist(),scale=np.maximum(hi-lo,1e-6).tolist())
    m=market_matrix(market,scale)
    result={}
    for kind in KINDS:
        w=portfolios(kind,x,mask)
        def objective(net,sl):
            share=net(m[sl]).sigmoid()
            sides=torch.cat([share,1-share],dim=1).unsqueeze(-1)
            return wealth(w[sl]*sides,r[sl],days[sl],kind)
        torch.manual_seed(42)
        path=OUT/f"{kind}_router.pt"
        net=fit(nn.Linear(m.shape[1],1),path,starts,objective)
        result[kind]=dict(sha256=sha(path),bias=net.bias.item(),coef=net.weight.detach().flatten().tolist())
    dump("fit.json",dict(router=result,market=list(market),scaling=scale,stocks=sha(OUT/"stocks.json"),
                         weeks=len(dates),windows=len(starts),missing=missing,first=str(dates[0]),last=str(dates[-1])))


def evaluate(phase):
    signal=study.calendar(phase)
    if phase=="validation":
        arms=["BASE",*ROUTES,"L","S",*PURE,*[k+"_HALF" for k in KINDS]]
    else:
        arms=study.phase_arms(OUT,phase,ROUTES)
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for side,name in lock["selected"].items():arms.extend([side,name])
    frame,schedule,original,experts=prior.baskets(phase,signal)
    directory=prior.STANDARD/("validation" if phase=="validation" else "history")
    orders={a:{} for a in arms}
    for day,z in signal.items():
        side,cap,sgn=("long",20,1) if z>0 else ("short",10,-1)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,s):1/cap for s in original.get((day,side),[])[:cap]}
        for arm,side,cap,sgn in (("L","long",20,1),("S","short",10,-1)):
            if arm in arms:orders[arm][day]={(sgn,s):1/cap for s in experts[day,side]}
    needed=[k for k in KINDS if any(k in a.split("_") for a in arms)]
    decisions=[]
    if needed:
        x,mask,syms,market=arrays(directory,signal.index,frame=frame)
        model=json.loads((OUT/"fit.json").read_text())
        assert list(market)==model["market"] and sha(OUT/"stocks.json")==model["stocks"]
        m=market_matrix(market,model["scaling"]).numpy()
        for k in needed:
            fitted=model["router"][k]
            share=1/(1+np.exp(-(m@fitted["coef"]+fitted["bias"])))
            books=portfolios(k,x,mask).numpy()
            for i,day in enumerate(signal.index):
                legs=[syms[books[i,j]>0].tolist() for j in (0,1)]
                for a in [arm for arm in arms if k in arm.split("_")]:
                    w={k+"_SOFT":share[i],k+"_HARD":float(share[i]>=.5),k+"_HALF":.5,"L_"+k:1.,"S_"+k:0.}[a]
                    pos={(1,s):w/20 for s in legs[0] if w}
                    pos.update({(-1,s):(1-w)/10 for s in legs[1] if w<1})
                    orders[a][day]=pos
                decisions.append(dict(date=day,model=k,long_share=share[i],n_long=len(legs[0]),n_short=len(legs[1])))
    save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(decisions).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    gate=characteristic.pure_gate
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ROUTES and gate(t,a,"BASE"),lambda t,a:gate(t,a,"BASE"))
    t=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str},float_precision="round_trip")
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    selected={}
    for side in ("L","S"):
        good=[a for a in PURE if a in arms and a.startswith(side+"_") and gate(t,a,side)]
        if good:selected[side]=max(good,key=lambda a:(ann.loc[a]-ann.loc[side]).min())
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",
         dict(selected=selected,metrics=sha(OUT/"validation_metrics.csv")))


def publish(attempt):
    src=ROOT/"outputs/characteristic_books_v1/a001/source"
    paths=[prior.M6,*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
           *[prior.TRAIN/n for n in ("weekly.parquet","market_features.csv","labels.parquet","sessions.parquet","manifest.json")]]
    for p in ("validation","history"):
        paths += [prior.STANDARD/p/n for n in ("weekly.parquet","market_features.csv")]
    study.publish("net_wealth_books",attempt,Path(__file__),ROOT/"docs/research_20261203_net_wealth_books_protocol.md",
                  [src/n for n in ("run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  paths,{"preflight":["ready.json"],"stocks":["stocks.json"],"router":["fit.json"],
                         "validation":["selection.json","pure_lock.json"],"history":["complete.json","pure_history.json"]},
                  prerequisite="side_experts_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        {"preflight":preflight,"stocks":stocks,"router":router,"validation":lambda:evaluate("validation"),
         "history":lambda:evaluate("test")}[sys.argv[1]]()
