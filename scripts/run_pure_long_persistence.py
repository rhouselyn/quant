"""Learn whether a long stock's edge persists beyond the next rebalance."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import run_pure_daily_backbone as daily
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/pure_daily_backbone_v1/a001"
SEEDS=(42,43)
MODES=("ONE","MULTI")
RULES=("FIXED","ONE","MULTI","TILT")


def labels(panel):
    f=pd.read_parquet(daily.LABELS,columns=["date","symbol","entry_at","exit_at","label_available_at","valid","ret"])
    q=f[f.valid&f.exit_at.gt(f.entry_at)&f.label_available_at.ge(f.exit_at)&f.label_available_at.lt(daily.CUTOFF)]
    schedule=q[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date").set_index("date")
    assert schedule.index.is_unique
    prices=q.pivot(index="date",columns="symbol",values="ret").reindex(columns=panel["names"]).loc[schedule.index].to_numpy()
    first=100*np.expm1(prices[:-3])
    continuous=np.ones(len(first),dtype=bool)
    for off in range(3):
        continuous&=(schedule.exit_at.iloc[off:off+len(first)].array.asi8
                     ==schedule.entry_at.iloc[off+1:off+1+len(first)].array.asi8)
    later=100*np.expm1(sum(prices[k:k+len(first)] for k in (1,2,3))/3)
    days=pd.DatetimeIndex(panel["dates"])
    pos=days.searchsorted(schedule.index[:len(first)],side="right")-1
    y=np.clip(np.stack([first,later],axis=-1),-40,40).astype("float32")
    cases=[]
    for i in np.flatnonzero(continuous&(pos>=31)):
        t=pos[i]
        known=panel["x"][t+np.arange(-31,1),:,-1].mean(0)>=.75
        ix=np.flatnonzero(np.isfinite(y[i]).all(-1)&known&panel["x"][t,:,-1].astype(bool))
        if len(ix)>=64:
            v=y[i,ix]
            cases.append((t,ix,v-v.mean(0)))
    assert len(cases)>650
    return cases


def get_cache():
    daily.OUT=PARENT
    return daily.get_panel()


class Retainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv1d(7,24,4,stride=4)
        self.mix=nn.Sequential(*(daily.CausalConv(24,k) for k in (1,2,4)))
        self.summary=nn.Sequential(nn.Linear(48,40),nn.LayerNorm(40),nn.GELU(),nn.Linear(40,2))

    def forward(self,x):
        h=self.mix(F.gelu(self.patch(x.transpose(1,2))))
        return self.summary(torch.cat([h[:,:,-1],h.mean(-1)],dim=-1))


def train(key):
    mode,s=key.split("_")
    seed=int(s)
    cache=get_cache()
    examples=labels(cache)
    torch.manual_seed(seed)
    model=Retainer()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    out=OUT/(key+".pt")
    begin=0
    if out.exists():
        st=torch.load(out,weights_only=True)
        model.load_state_dict(st["net"]);opt.load_state_dict(st["opt"]);begin=st["step"]
    offsets=np.arange(-31,1)
    for step in range(begin,480):
        rng=np.random.default_rng(seed*10000+step)
        x,y=[],[]
        for i in rng.integers(len(examples),size=4):
            day,names,t=examples[i]
            positions=rng.choice(len(names),64,replace=False)
            x.append(cache["x"][(day+offsets)[:,None],names[positions]].transpose(1,0,2))
            y.append(t[positions])
        score=model(torch.from_numpy(np.concatenate(x))).reshape(4,64,2)
        observed=torch.from_numpy(np.stack(y))
        channels=1 if mode=="ONE" else 2
        z=score[...,:channels]
        real=observed[...,:channels]
        loss=F.huber_loss(z,real,delta=3.)
        imputed=F.softmax(real.clamp(-18,18)/3,dim=1)
        loss=loss-1.2*(F.log_softmax(z/3,dim=1)*imputed).sum(1).mean()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%80==0:
            save(out,lambda p:torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),step=step+1),p))
            print(key,step+1,float(loss.detach()),flush=True)
    pure.dump(OUT/(key+".json"),dict(weights=sha(out),weeks=len(examples),steps=480))


def predict(cache,days,mode):
    date_index=pd.DatetimeIndex(cache["dates"])
    pos=date_index.searchsorted(days,side="right")-1
    assert (days-date_index[pos]).days.max()<=10
    nets=[]
    for seed in SEEDS:
        name=f"{mode}_{seed}"
        path=OUT/(name+".pt")
        assert sha(path)==pure.read(OUT/"fit.json")[name]["weights"]
        net=Retainer().eval()
        net.load_state_dict(torch.load(path,weights_only=True)["net"])
        nets.append(net)
    table={}
    with torch.inference_mode():
        for d,i in zip(days,pos):
            mat=cache["x"][i+np.arange(-31,1)].transpose(1,0,2).copy()
            ok=(mat[:,:,-1].mean(1)>=.75)&mat[:,-1,-1].astype(bool)
            x=torch.from_numpy(mat[ok])
            p=np.mean([m(x).numpy() for m in nets],axis=0)
            score=p[:,0] if mode=="ONE" else .65*p[:,0]+.35*p[:,1]
            table[d]=pd.Series(score,index=cache["names"][ok])
    return table


def retain(b, previous, eligible, scores):
    w=b.copy()
    released=sorted(previous.keys()-b.keys() & eligible)
    entrants=sorted(b.keys()-previous.keys())
    if not released or not entrants:
        return w,[]
    ceiling=.5*min(sum(previous[s] for s in released),sum(b[s] for s in entrants))
    donor={s:b[s] for s in entrants}
    capacity={s:previous[s] for s in released}
    if scores is None:
        total=ceiling
        for s in donor:
            w[s]-=total*donor[s]/sum(donor.values())
        for s in capacity:
            w[s]=total*capacity[s]/sum(capacity.values())
        return w,[]
    candidates=[(float(scores[s]-scores[n]),s,n) for s in entrants for n in released if s in scores.index and n in scores.index]
    records=[]
    for gap,s,n in sorted(candidates):
        q=min(ceiling,donor[s],capacity[n])
        if gap>=.60 or ceiling<1e-12:
            break
        if q<=1e-12:
            continue
        w[s]-=q; w[n]=w.get(n,0.)+q
        donor[s]-=q;capacity[n]-=q;ceiling-=q
        records.append((s,n,gap,q))
    return w,records


def evaluate(phase):
    if phase=="validation":
        rules=RULES
    else:
        lock=pure.read(OUT/"selection.json")
        assert lock["fit"]==sha(OUT/"fit.json") and lock["metrics"]==sha(OUT/"validation_metrics.csv")
        rules=[lock["selected"]["L"]] if lock["selected"]["L"] else []
    short=pure.incumbent(phase,"S")
    days=pd.DatetimeIndex(short[0].date.unique()).sort_values()
    frame,schedule,candidates=study.phase_inputs(phase,pd.Series(0.,index=days))
    daily.OUT=OUT
    reference=daily.long_reference(phase,days,frame,schedule)
    by={"L":[reference]}
    trace=[]
    if rules:
        data=get_cache()
        forecasts={m:predict(data,days,m) for m in MODES if m in rules or (m=="MULTI" and "TILT" in rules)}
        base={d:g.set_index("symbol").desired.to_dict() for d,g in reference[1].groupby("date")}
        observed=frame.set_index(["date","symbol"]).long_entry.to_dict()
        for k in rules:
            old,old_reference,plans={},{},{}
            for i,d in enumerate(days):
                original=base[d]
                if k=="TILT":
                    actual=daily.choose("TILT",pd.Series(original),forecasts["MULTI"][d],[],20).to_dict()
                    comparisons=[]
                else:
                    past={s:min(w,old_reference[s]) for s,w in old.items() if i and s in old_reference and observed.get((days[i-1],s),False)}
                    eligible=set(candidates.get((d,"long"),[]))
                    scores=None if k=="FIXED" else forecasts[k][d]
                    actual,comparisons=retain(original,past,eligible,scores)
                trace.extend((d,k,*v) for v in comparisons)
                assert np.isclose(sum(actual.values()),sum(original.values()),atol=1e-12) and min(actual.values())>=-1e-12
                plans[d]={(1,s):v for s,v in actual.items() if v>1e-12}
                old,old_reference=actual,original
            by["L"].append(study.ledger(OUT,phase,"L_"+k,frame,schedule,plans))
    save(OUT/(phase+"_comparisons.parquet"),lambda p:pd.DataFrame(trace,columns=[
        "date","rule","entrant","holder","estimated_advantage_pp","weight_retained"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,by)


def preflight():
    x=torch.randn(5,32,7)
    m=Retainer()
    (m(x)**2).mean().backward()
    assert m(x).shape==(5,2) and torch.isfinite(m.patch.weight.grad).all()
    b={"a":.5,"c":.5};prev={"b":.5,"c":.5}
    z,_=retain(b,prev,{"a","b","c"},pd.Series(dict(a=-1,b=1,c=0)))
    assert z=={"a":.25,"b":.25,"c":.5}
    z,_=retain(b,prev,{"a","c"},None)
    assert z==b
    pure.dump(OUT/"ready.json",dict(input_channels=7,retention_preserves_budget=True,eligibility_checked=True))


def publish():
    src=PARENT/"source"
    dependencies=[src/k for k in ("run_pure_daily_backbone.py","pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[daily.LABELS,daily.PAIR43,*pure.inputs(),PARENT/"panel.npz",PARENT/"data.json",
           *[daily.RANKS/p/"ranks.parquet" for p in ("validation","test")]]
    stages={"preflight":["ready.json"]}
    for m in MODES:
        for s in SEEDS:
            k=f"{m}_{s}";stages[k]=[k+".pt",k+".json"]
    stages.update(lock=["fit.json"],validation=["selection.json","validation_comparisons.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_long_persistence","a001",Path(__file__),ROOT/"docs/research_20261204_pure_long_persistence_protocol.md",
                  dependencies,files,stages,prerequisite="pure_daily_backbone_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    elif a=="lock":
        pure.dump(OUT/"fit.json",{f"{m}_{s}":pure.read(OUT/f"{m}_{s}.json") for m in MODES for s in SEEDS})
    elif a in ("validation","history"):
        evaluate("validation" if a=="validation" else "test")
    else:
        train(a)

