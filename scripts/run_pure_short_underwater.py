"""Test whether expected broad-market upside controls risk in the original short account."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import run_pure_external_stocks as alpha
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
ALPHA = ROOT/"outputs/pure_external_stocks_v1/a001"
QUOTES = ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
LABELS = ROOT/"outputs/dataset_v2/snapshots/BQ_F0_r2/labels.parquet"
CUT = pd.Timestamp("2018",tz="Asia/Shanghai")
POLICIES = ("STATIC90", "STATIC85", "RISK", "RISK_BASE")
SEEDS = (42,43)


def market_features():
    cols = ["date","symbol","close","open","volume","amount"]
    f = pd.read_parquet(QUOTES, columns=cols, filters=[("date","<=",pd.Timestamp("2026-10-09"))])
    f = f[f.volume.gt(0)&f.close.gt(0)&f.open.gt(0)]
    op,cl,amt = [f.pivot(index="date",columns="symbol",values=c).sort_index() for c in ("open","close","amount")]
    liquid = amt.rolling(5,min_periods=3).sum().rank(axis=1,pct=True).gt(.60)
    daily = cl.pct_change(fill_method=None)
    gap = op/cl.shift()-1
    intraday = cl/op-1
    few = {}
    for k, b in (("gap",gap),("day",intraday),("total",daily)):
        b = b.where(liquid).clip(-.25,.25)
        few[k+"_mean"] = b.mean(1)*100
        few[k+"_positive"] = b.clip(lower=0).mean(1)*100
        few[k+"_negative"] = -b.clip(upper=0).mean(1)*100
        few[k+"_p90"] = b.quantile(.90,axis=1)*100
    d = pd.DataFrame(few)
    summaries = pd.concat([d.rolling(window,min_periods=window).mean().add_suffix("_"+str(window)) for window in (5,20)],axis=1)
    weekly = summaries.resample("W-FRI").last()
    lp = liquid.astype(int).resample("W-FRI").last()
    return weekly, lp


class Squeeze(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.short = nn.Sequential(nn.Linear(size//2,32),nn.LayerNorm(32),nn.SiLU())
        self.long = nn.Sequential(nn.Linear(size//2,32),nn.LayerNorm(32),nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(64,24),nn.SiLU(),nn.Linear(24,2))

    def forward(self,x):
        u,v=x.chunk(2,dim=-1)
        prob, severity = self.readout(torch.cat((self.short(u),self.long(v)),dim=-1)).unbind(-1)
        return prob, F.softplus(severity)


def build():
    x,liquid = market_features()
    f = pd.read_parquet(LABELS, columns=["date","symbol","valid","ret","entry_at","exit_at","label_available_at"])
    f=f[f.valid&f.entry_at.lt(f.exit_at)&f.exit_at.le(f.label_available_at)&f.label_available_at.lt(CUT)]
    y=100*np.expm1(f.pivot(index="date",columns="symbol",values="ret")).clip(-.4,.4)
    p=y.where(liquid.reindex_like(y).eq(1))
    broad=p.mean(1).where(p.notna().sum(1).ge(30))
    z=x.join(broad.rename("target")).dropna(subset=list(x))
    path = OUT/"panel.parquet"
    save(path, lambda p:z.to_parquet(p))
    pure.dump(OUT/"data.json",dict(panel=sha(path),train_weeks=int(z.target.notna().sum()),
                                    last_label=f.label_available_at.max().isoformat()))


def data():
    p=OUT/"panel.parquet"
    assert sha(p)==pure.read(OUT/"data.json")["panel"]
    return pd.read_parquet(p)


def normalized(df, cfg):
    return torch.from_numpy(np.clip((df.to_numpy()-cfg["med"])/cfg["scale"],-5,5).astype("float32"))


def train(seed):
    f=data().dropna(subset=["target"])
    assert len(f)>750 and (f.index<pd.Timestamp("2018")).all()
    x=f.drop(columns="target")
    q=x.quantile([.25,.5,.75])
    cfg=dict(med=q.iloc[1].tolist(),scale=(q.iloc[2]-q.iloc[0]).clip(lower=.02).tolist())
    features=normalized(x,cfg)
    gain=torch.from_numpy(f.target.to_numpy(dtype="float32"))
    event=gain.gt(2.5)
    magnitude=torch.log1p(F.relu(gain-2.5))
    torch.manual_seed(seed)
    net=Squeeze(features.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.04)
    p=OUT/f"s{seed}.pt"
    begin=0
    if p.exists():
        old=torch.load(p,weights_only=True)
        net.load_state_dict(old["net"])
        opt.load_state_dict(old["opt"])
        begin=old["step"]
    for step in range(begin,360):
        ix=np.random.default_rng(seed+step*111).choice(len(f),96,replace=False)
        probs, tail=net(features[ix])
        hit=event[ix]
        assert hit.any()
        loss=F.binary_cross_entropy_with_logits(probs,hit.float())+.5*F.huber_loss(tail[hit],magnitude[ix][hit],delta=.8)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step+1)%60==0:
            save(p,lambda out:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=step+1),out))
            print(seed, step+1, float(loss.detach()), flush=True)
    with torch.no_grad():
        l,m=net(features)
        v=(l.sigmoid()*torch.expm1(m)).numpy()
    lo,med,hi=np.quantile(v,[.25,.5,.75])
    pure.dump(OUT/f"s{seed}.json",dict(**cfg,weights=sha(p),center=float(med),spread=max(float(hi-lo),.025),
                                      columns=x.columns.to_list(),weeks=len(f),positive=int(event.sum())))


def exposure(raw):
    return .80+.18/(1+np.exp(np.clip(raw,-8,8)))


def forecast(days):
    x=data().drop(columns="target")
    view=x.reindex(days)
    known=view.notna().all(1)
    pieces=[]
    for seed in SEEDS:
        r=pure.read(OUT/"fit.json")[str(seed)]
        p=OUT/f"s{seed}.pt"
        assert sha(p)==r["weights"] and list(x)==r["columns"]
        net=Squeeze(len(x.columns)).eval()
        net.load_state_dict(torch.load(p,weights_only=True)["net"])
        with torch.no_grad():
            l,m=net(normalized(view.fillna(0.),r))
        q=l.sigmoid().numpy()
        tail=torch.expm1(m).numpy()
        pieces.append(pd.DataFrame(dict(probability=q,severity=tail,expected=q*tail,
                                         risk=(q*tail-r["center"])/r["spread"]),index=days))
    f=sum(pieces)/len(SEEDS)
    f["scale"]=f.risk.map(exposure).where(known,.9)
    return f.where(known, axis=0).assign(scale=f.scale)


def local_weights(phase, days, orders):
    alpha.OUT = ALPHA
    pack = alpha.load_panel()
    assert all(pack["symbols"][pack["local"]][i] < pack["symbols"][pack["local"]][i+1] for i in range(int(pack["local"].sum())-1))
    ix = pd.DatetimeIndex(pack["days"]).get_indexer(days)
    assert (ix>=0).all()
    pred = alpha.predict(pack,ix,"S","LOCAL")
    syms = pack["symbols"][pack["local"]]
    by_date={}
    for i,d in enumerate(days):
        ref=orders.get(d,pd.Series(dtype=float))
        s=pd.Series(pred[i].sum(1),index=syms).reindex(ref.index).dropna()
        if len(s)>1:
            r=(s.rank()-1)/(len(s)-1)*2-1
            w=ref.loc[s.index]*(1+.5*r)
            ref=ref.copy()
            ref.loc[s.index]=w*ref.loc[s.index].sum()/w.sum()
        by_date[d]=ref
    if phase=="validation":
        original=pd.read_parquet(ALPHA/"validation_attribution.parquet",filters=[("side","=","S"),("rule","=","LOCAL")])
        expected=original.set_index(["date","symbol"]).weight.sort_index()
        got=pd.concat(by_date,names=["date","symbol"]).sort_index()
        assert expected.index.equals(got.index)
        np.testing.assert_allclose(expected,got,atol=1e-12,rtol=0)
    return by_date


def evaluate(phase):
    rules=pure.requested(OUT,phase,POLICIES)["S"]
    base=pure.incumbent(phase,"S")
    books={"S":[base]}
    if rules:
        days=pd.DatetimeIndex(base[0].date.unique()).sort_values()
        frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
        old={d:g.set_index("symbol").desired for d,g in base[1].groupby("date")}
        weights=local_weights(phase,days,old)
        risk=forecast(days)
        weights_out=[]
        for k in rules:
            orders={}
            for d in days:
                if k=="RISK_BASE":
                    w=old.get(d,pd.Series(dtype=float))
                else:
                    w=weights[d]
                scale={"STATIC90":.9,"STATIC85":.85,"RISK":risk.loc[d,"scale"],"RISK_BASE":risk.loc[d,"scale"]}[k]
                orders[d]={(-1,n):v*scale for n,v in w.items()}
                weights_out.append((d,k,float(w.sum()),float(w.sum()*scale),scale))
            books["S"].append(study.ledger(OUT,phase,"S_"+k,frame,schedule,orders))
        save(OUT/(phase+"_risk.parquet"),lambda p:risk.to_parquet(p))
        save(OUT/(phase+"_budget.parquet"),lambda p:pd.DataFrame(weights_out,columns=[
             "date","rule","unscaled","gross","scale"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    torch.manual_seed(42)
    net=Squeeze(24)
    y,v=net(torch.rand(10,24))
    assert y.shape==v.shape==(10,) and v.ge(0).all()
    assert .80 < exposure(3) < exposure(0) < exposure(-3) < .98
    k=pure.read(ALPHA/"fit.json")
    for s in SEEDS:
        assert sha(ALPHA/f"LOCAL_S{s}.pt")==k[f"LOCAL_S{s}"]["weights"]
    pure.dump(OUT/"ready.json",dict(two_time_scales=True,decreasing_size=True,local_short_models_verified=True))


def publish():
    deps=[ROOT/"scripts/pure_sleeve_study.py",ALPHA/"source/run_pure_external_stocks.py",ROOT/"scripts/run_cross_rank_expert.py",
          ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py"]
    inputs=[QUOTES,LABELS,*pure.inputs(),*[ALPHA/n for n in ("fit.json","panel.npz","data.json","LOCAL_S42.pt","LOCAL_S43.pt",
                                                                          "validation_attribution.parquet")]]
    stages={"preflight":["ready.json"],"build":["panel.parquet","data.json"],"s42":["s42.pt","s42.json"],"s43":["s43.pt","s43.json"],
            "lock":["fit.json"],"validation":["selection.json","validation_budget.parquet"],"history":["complete.json","test_metrics.csv"]}
    study.publish("pure_short_underwater","a001",Path(__file__),ROOT/"docs/research_20261204_pure_short_underwater_protocol.md",
                  deps,inputs,stages,prerequisite="pure_external_stocks_a001_validation")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("preflight","build","publish"):
        {"preflight":preflight,"build":build,"publish":publish}[a]()
    elif a=="lock":
        pure.dump(OUT/"fit.json",{str(s):pure.read(OUT/f"s{s}.json") for s in SEEDS})
    elif a in ("validation","history"):
        evaluate("validation" if a=="validation" else "test")
    else:
        train(int(a[1:]))

