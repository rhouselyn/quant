"""Train standalone stock scorers on securities inside or outside the traded universe."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
QUOTES=ROOT/"data/sw_full_1893/raw_2004"
CAL=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
NAMES=("momentum","overnight_and_intraday","range_and_position","up_down_variation","activity","distance_to_extremes")
DOMAINS=("LOCAL","OUTSIDE","BALANCED")
RULES=("LOWVOL",*DOMAINS,"POOL","RANK")
SEEDS=(42,43)


def features(frame,calendar):
    # Reindex first, so a suspension never joins two non-consecutive opens.
    f=frame.set_index("date").sort_index()
    assert f.index.is_unique
    f=f.reindex(calendar)
    f=f.where(f.volume.gt(0)&f[["open","high","low","close"]].gt(0).all(axis=1),axis=0)
    c,o,h,l,v=f.close,f.open,f.high,f.low,f.volume
    r=c.pct_change(fill_method=None)
    gap=o/c.shift()-1
    intra=c/o-1
    ran=h/l-1
    pos=((c-l)/(h-l).where(h>l)-.5).fillna(0.)
    base=v.rolling(20,min_periods=14).mean()
    hi=h.rolling(20,min_periods=14).max()
    lo=l.rolling(20,min_periods=14).min()
    cols=[100*r,100*(c/c.shift(5)-1),100*(c/c.shift(20)-1),
          100*gap.rolling(5,min_periods=4).mean(),100*intra.rolling(5,min_periods=4).mean(),100*(gap-intra),
          100*ran,100*ran.rolling(10,min_periods=7).mean(),2*pos,
          100*r.rolling(20,min_periods=14).std(),100*r.clip(lower=0).rolling(20,min_periods=14).mean(),
          100*r.clip(upper=0).abs().rolling(20,min_periods=14).mean(),
          np.log(v/base),np.log(v.rolling(5,min_periods=4).mean()/base),np.sign(r)*np.log1p(v/base),
          100*(c/hi-1),100*(c/lo-1),100*(hi/lo-1)]
    return np.stack(cols,axis=-1),o.to_numpy()


def build():
    a=pd.read_parquet(CAL,columns=["date","symbol","volume"],filters=[("date","<=",pd.Timestamp("2026-10-09"))])
    live=set(a.symbol)
    sessions=pd.DatetimeIndex(a.loc[a.volume.gt(0),"date"].unique()).sort_values()
    sessions=sessions[sessions>=pd.Timestamp("2003-12-01")]
    days=pd.date_range("2004-01-02","2026-10-09",freq="W-FRI")
    close_ix=sessions.searchsorted(days,side="right")-1
    entry=sessions.searchsorted(days,side="right")
    end=sessions.searchsorted(days+pd.Timedelta(days=7),side="right")
    valid=(end<len(sessions))&(end>entry)
    valid&=sessions[np.minimum(end,len(sessions)-1)]<pd.Timestamp("2018")
    files=sorted(QUOTES.glob("*.parquet"))
    syms=np.array([p.stem for p in files],dtype="U16")
    local=np.isin(syms,list(live))
    data=np.full((len(days),len(files),18),np.nan,dtype="float32")
    returns=np.full((len(days),len(files)),np.nan,dtype="float32")
    for i,p in enumerate(files):
        boundary=days[-1] if local[i] else pd.Timestamp("2017-12-31")
        df=pd.read_parquet(p,filters=[("date","<=",boundary)])
        if df.empty:
            continue
        assert df.symbol.eq(p.stem).all()
        x,op=features(df,sessions)
        use=days<=boundary
        data[use,i]=x[close_ix[use]]
        returns[valid,i]=100*(op[end[valid]]/op[entry[valid]]-1)
    usable=np.isfinite(data).all(-1)
    counts={d:int((usable&np.isfinite(returns)&mask[None,:]).sum()) for d,mask in (("LOCAL",local),("OUTSIDE",~local))}
    assert len(files)==1893 and local.sum()==577 and min(counts.values())>180000
    def write(p):
        with p.open("wb") as f:
            np.savez_compressed(f,x=np.nan_to_num(data,nan=0.,posinf=0.,neginf=0.),ok=usable,local=local,
                                y=returns,days=days.to_numpy(),symbols=syms)
    path=OUT/"panel.npz"
    save(path,write)
    pure.dump(OUT/"data.json",dict(panel=sha(path),stock_weeks=counts,local=int(local.sum()),outside=int((~local).sum()),
                                   outside_labelled=int((np.isfinite(returns)&usable)[:,~local].any(0).sum()),
                                   last_training_exit=str(sessions[end[valid][-1]].date())))


class StockAdditive(nn.Module):
    def __init__(self):
        super().__init__()
        self.shapes=nn.ModuleList(nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2)) for _ in NAMES)

    def forward(self,x):
        return torch.stack([m(x[...,i*3:i*3+3]) for i,m in enumerate(self.shapes)],dim=-2)


def load_panel():
    path=OUT/"panel.npz"
    assert sha(path)==pure.read(OUT/"data.json")["panel"]
    with np.load(path) as f:
        return {k:f[k] for k in f.files}


def train(side,domain,seed):
    d=load_panel()
    sign=1 if side=="L" else -1
    target=sign*np.clip(d["y"],-40.,40.)
    mask=d["ok"]&np.isfinite(target)
    groups={s:mask&(d["local"] if s=="LOCAL" else ~d["local"])[None,:] for s in ("LOCAL","OUTSIDE")}
    used=mask if domain=="BALANCED" else groups[domain]
    sample=d["x"][used][::5]
    lo,med,hi=np.percentile(sample,[25,50,75],axis=0)
    scale=np.maximum(hi-lo,.05).astype("float32")
    med=med.astype("float32")
    x=d["x"]
    ids={s:[(i,np.flatnonzero(z)) for i,z in enumerate(g) if z.sum()>=40] for s,g in groups.items()}
    means={s:np.divide(np.where(g,target,0).sum(1),g.sum(1).clip(1)) for s,g in groups.items()}
    torch.manual_seed(seed)
    net=StockAdditive()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    key=domain+"_"+side+str(seed)
    path=OUT/(key+".pt")
    start=0
    if path.exists():
        ck=torch.load(path,weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);start=ck["step"]
    for t in range(start,500):
        rng=np.random.default_rng(seed*10000+t)
        rows,stocks,mu=[],[],[]
        for k in range(8):
            s=("LOCAL","OUTSIDE")[k%2] if domain=="BALANCED" else domain
            day,pool=ids[s][rng.integers(len(ids[s]))]
            stock=rng.choice(pool,64,replace=len(pool)<64)
            rows.extend([day]*64);stocks.extend(stock);mu.extend([means[s][day]]*64)
        feat=torch.from_numpy(np.clip((x[rows,stocks]-med)/scale,-5,5))
        y=torch.from_numpy(target[rows,stocks])
        rel=y-torch.tensor(mu,dtype=torch.float32)
        pred=net(feat).sum(-2)
        exp,tail=pred.unbind(-1)
        # Within the same date, train the ranking more heavily when the realized gap is larger.
        r=rel.reshape(8,64)
        v=exp.reshape(8,64)
        gap=r[:,:32]-r[:,32:]
        pair=F.softplus(-gap.sign()*(v[:,:32]-v[:,32:]))*gap.abs().clamp(max=8)/4
        loss=F.huber_loss(exp,rel,delta=4)+.35*F.huber_loss(tail,F.relu(-y-5),delta=3)+.5*pair.mean()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if (t+1)%100==0:
            save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=t+1),p))
            print(key,t+1,float(loss.detach()),flush=True)
    pure.dump(OUT/(key+".json"),dict(weights=sha(path),median=med.tolist(),scale=scale.tolist(),train_rows=int(used.sum()),
                                     contribution=NAMES,steps=500))


def predict(d,pos,side,domain):
    ok=d["ok"][pos][:,d["local"]]
    x=d["x"][pos][:,d["local"]]
    preds=[]
    for seed in SEEDS:
        key=domain+"_"+side+str(seed)
        ck=pure.read(OUT/"fit.json")[key]
        path=OUT/(key+".pt")
        assert sha(path)==ck["weights"]
        net=StockAdditive().eval()
        net.load_state_dict(torch.load(path,weights_only=True)["net"])
        z=np.clip((x-np.array(ck["median"],dtype="float32"))/np.array(ck["scale"],dtype="float32"),-5,5)
        parts=[]
        with torch.no_grad():
            for days in np.array_split(z,max(1,len(z)//12)):
                out=net(torch.from_numpy(days))
                parts.append((out[...,0]-.5*out[...,1]).numpy())
        preds.append(np.concatenate(parts))
    values=np.mean(preds,axis=0)
    values[~ok]=np.nan
    return values


def evaluate(phase):
    selected=pure.requested(OUT,phase,RULES)
    base={s:pure.incumbent(phase,s) for s in selected}
    books={s:[a] for s,a in base.items()}
    if any(selected.values()):
        d=load_panel()
        days=pd.DatetimeIndex(base["L"][0].date.unique()).sort_values()
        idx=pd.DatetimeIndex(d["days"]).get_indexer(days)
        assert min(idx)>=0
        local=d["symbols"][d["local"]]
        frame,schedule,names=study.phase_inputs(phase,pd.Series(0.,index=days))
        trace=[]
        for s,rules in selected.items():
            sign,word,cap=(1,"long",20) if s=="L" else (-1,"short",10)
            original={day:g.set_index("symbol").desired for day,g in base[s][1].groupby("date")}
            modes={k if k in DOMAINS else "BALANCED" for k in rules if k!="LOWVOL"}
            outputs={m:predict(d,idx,s,m) for m in modes}
            for k in rules:
                plans={}
                for j,day in enumerate(days):
                    b=original.get(day,pd.Series(dtype=float))
                    if k=="LOWVOL":
                        ok=d["ok"][idx[j],d["local"]]
                        score=pd.Series(np.where(ok,-d["x"][idx[j],d["local"],9],np.nan),index=local)
                    else:
                        parts=outputs[k if k in DOMAINS else "BALANCED"][j]
                        score=pd.Series(parts.sum(-1),index=local)
                    if k in ("POOL","RANK") and len(b):
                        eligible=names.get((day,word),[])
                        scope=eligible if k=="RANK" else sorted(set(eligible[:2*cap])|set(b.index))
                        pick=score.reindex(scope).dropna().sort_index().sort_values(ascending=False,kind="stable").head(cap)
                        alternative=pd.Series(b.sum()/cap,index=pick.index)
                        weight=alternative if k=="RANK" else b.add(alternative,fill_value=0)*.5
                    else:
                        weight=b.copy()
                        z=score.reindex(b.index).dropna()
                        if len(z)>=2:
                            rank=(z.rank()-1)/(len(z)-1)*2-1
                            v=b.loc[z.index]*(1+.5*rank)
                            weight.loc[z.index]=v*b.loc[z.index].sum()/v.sum()
                    assert weight.ge(0).all() and weight.sum()<=b.sum()+1e-10
                    plans[day]={(sign,n):v for n,v in weight.items() if v>0}
                    for n,v in weight.items():
                        q=score.get(n,np.nan)
                        comps=parts[np.searchsorted(local,n)].tolist() if k!="LOWVOL" and np.isfinite(q) else [np.nan]*len(NAMES)
                        trace.append((day,s,k,n,b.get(n,0.),v,q,*comps))
                books[s].append(study.ledger(OUT,phase,s+"_"+k,frame,schedule,plans))
        cols=["date","side","rule","symbol","base","weight","score",*NAMES]
        save(OUT/f"{phase}_attribution.parquet",lambda p:pd.DataFrame(trace,columns=cols).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    rng=np.random.default_rng(42)
    dates=pd.bdate_range("2011-01-01",periods=100)
    price=np.exp(3+np.cumsum(rng.normal(0,.02,len(dates))))
    f=pd.DataFrame(dict(date=dates,open=price,high=price*1.02,low=price*.97,close=price*1.01,volume=100+price))
    x,_=features(f,dates)
    f.loc[60:,["open","high","low","close"]]*=2
    y,_=features(f,dates)
    np.testing.assert_equal(x[:60],y[:60])
    f.loc[58,"volume"]=0
    z,op=features(f,dates)
    assert not np.isfinite(op[58]) and not np.isfinite(z[58]).all()
    net=StockAdditive()
    v=net(torch.ones(2,18));assert v.shape==(2,6,2)
    pure.dump(OUT/"ready.json",dict(future_quote_check=True,suspended_open_check=True,groups=NAMES))


def publish():
    files=[CAL,*sorted(QUOTES.glob("*.parquet")),*pure.inputs()]
    deps=[ROOT/"scripts"/n for n in ("pure_sleeve_study.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    stages={"preflight":["ready.json"],"build":["panel.npz","data.json"]}
    for domain in DOMAINS:
        for s in ("L","S"):
            for seed in SEEDS:
                k=domain+"_"+s+str(seed)
                stages[k]=[k+".pt",k+".json"]
    stages.update(lock=["fit.json"],validation=["selection.json","validation_attribution.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_external_stocks","a001",Path(__file__),ROOT/"docs/research_20261204_pure_external_stocks_protocol.md",deps,files,stages,prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("preflight","build","publish"):
        {"preflight":preflight,"build":build,"publish":publish}[a]()
    elif a=="lock":
        keys=[m+"_"+s+str(i) for m in DOMAINS for s in ("L","S") for i in SEEDS]
        pure.dump(OUT/"fit.json",{k:pure.read(OUT/(k+".json")) for k in keys})
    elif a in ("history","validation"):
        evaluate("test" if a=="history" else a)
    else:
        domain,member=a.split("_")
        train(member[0],domain,int(member[1:]))
