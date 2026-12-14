"""Fine tune the pure-short convolution with or without contextual attention among held stocks."""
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

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
BASE=ROOT/"outputs/pure_daily_backbone_v1/a001"
CONTROL=ROOT/"outputs/pure_backbone_execution_v1/a002"
OOF=ROOT/"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet"
SEEDS=(42,43)
MODES=("INDEPENDENT","PEERS")
M=6
OFF=np.arange(1-daily.WINDOW,1)


class Context(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.conv=daily.DailyBackbone("CONV")
        self.input=nn.Linear(6,24)
        self.mode=mode
        if mode=="PEERS":
            self.peer=nn.MultiheadAttention(24,4,dropout=0.,batch_first=True)
            self.norm=nn.LayerNorm(24)
        self.out=nn.Linear(24,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        batches,count=x.shape[:2]
        parts=self.conv(x.flatten(0,1)).reshape(batches,count,3,2)
        expected,tail=parts.sum(2).unbind(-1)
        z=F.gelu(self.input(parts.flatten(-2)))
        if self.mode=="PEERS":
            z=self.norm(z+self.peer(z,z,z,need_weights=False)[0])
        return expected-.5*tail+self.out(z).squeeze(-1)


def allocate(score,anchor):
    center=score-(score*anchor).sum(-1,keepdim=True)/anchor.sum(-1,keepdim=True)
    w=anchor*(1+.35*torch.tanh(center/.85))
    return w/w.sum(-1,keepdim=True)*anchor.sum(-1,keepdim=True)


def path(w,returns,names,days):
    previous=torch.zeros_like(w[0])
    net=[]
    for i,weight in enumerate(w):
        if i:
            match=names[i,:,None].eq(names[i-1,None,:]).to(w.dtype)
            shared=match@previous
            turn=(weight-shared).abs().sum()+(previous*(1-match.sum(0))).sum()
        else:
            turn=weight.sum()
        loan=weight.sum()*.12*days[i]/365
        value=-(weight*returns[i]).sum()-.003*turn-loan
        net.append(value)
        previous=weight*(1+returns[i])/(1+value)
    return torch.stack(net)


def train_windows(data):
    q=pd.read_parquet(daily.LABELS,columns=["date","symbol","valid","entry_at","exit_at","label_available_at","ret"])
    ok=q.valid&q.exit_at.gt(q.entry_at)&q.label_available_at.ge(q.exit_at)&q.label_available_at.lt(daily.CUTOFF)
    f=pd.read_parquet(OOF,columns=["date","symbol","amount","score_short","decision_at","fold_cutoff"])
    assert f.fold_cutoff.le(f.decision_at).all()
    f=f[f.amount.gt(0)].copy()
    f=f[f.groupby("date").amount.rank(pct=True).gt(.60)]
    f=f.merge(q[ok],on=["date","symbol"],validate="one_to_one")
    dates=pd.DatetimeIndex(data["dates"])
    symbols=pd.Index(data["names"])
    weekly=[]
    for d,g in f.groupby("date"):
        end=dates.searchsorted(d,side="right")-1
        ids=symbols.get_indexer(g.symbol)
        assert min(ids)>=0
        valid=(data["x"][end+OFF][:,ids,-1].mean(0)>=.75)&data["x"][end,ids,-1].astype(bool)
        t=g[valid&np.isfinite(g.score_short)].sort_values(["score_short","symbol"]).head(16)
        if len(t)==16:
            i,o=t.entry_at.iloc[0],t.exit_at.iloc[0]
            weekly.append((i,o,end,symbols.get_indexer(t.symbol),np.expm1(t.ret.to_numpy()).clip(-.4,.4)))
    windows=[weekly[i:i+M] for i in range(len(weekly)-M+1) if all(
             weekly[j][1]==weekly[j+1][0] for j in range(i,i+M-1))]
    assert len(windows)>300
    return windows


def train(key):
    mode,s=key.split("_");seed=int(s)
    daily.OUT=BASE
    d=daily.get_panel()
    samples=train_windows(d)
    torch.manual_seed(seed)
    model=Context(mode)
    initial=f"S_CONV_LIST_{seed}"
    u=BASE/(initial+".pt")
    assert sha(u)==pure.read(BASE/"fit.json")[initial]["weights"]
    model.conv.load_state_dict(torch.load(u,weights_only=True)["net"])
    opt=torch.optim.AdamW(model.parameters(),lr=.00028,weight_decay=.015)
    loc=OUT/(key+".pt")
    begin=0
    if loc.exists():
        st=torch.load(loc,weights_only=True)
        model.load_state_dict(st["net"]);opt.load_state_dict(st["opt"]);begin=st["step"]
    for step in range(begin,400):
        rng=np.random.default_rng(seed*1000+step)
        count=16 if step%2 else 10
        target=torch.full((M,count),.72/count)
        loss=0.
        for j in rng.integers(len(samples),size=2):
            selected=samples[j]
            ids=np.stack([r[3][:count] for r in selected])
            r=torch.tensor(np.stack([r[4][:count] for r in selected]),dtype=torch.float32)
            x=torch.from_numpy(np.stack([d["x"][(z[2]+OFF)[:,None],s].transpose(1,0,2) for z,s in zip(selected,ids)]))
            durations=[(z[1]-z[0]).total_seconds()/86400 for z in selected]
            score=model(x)
            w=allocate(score,target)
            net=path(w,r,torch.from_numpy(ids),durations)
            ref=path(target,r,torch.from_numpy(ids),durations)
            gain=100*(torch.log1p(net)-torch.log1p(ref))
            payoff=-100*r-50*F.relu(r-.05)
            relative=F.huber_loss(score-score.mean(-1,keepdim=True),payoff-payoff.mean(-1,keepdim=True),delta=2.)
            loss+=.22*relative-gain.mean()+.45*F.relu(-gain).topk(2).values.mean()
        loss=loss/2
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if (step+1)%80==0:
            save(loc,lambda p:torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),step=step+1),p))
            print(key,step+1,float(loss.detach()),flush=True)
    pure.dump(OUT/(key+".json"),dict(weights=sha(loc),windows=len(samples),steps=400))


def evaluate(phase):
    rules=pure.requested(OUT,phase,MODES)["S"]
    root=CONTROL
    receipts=pure.read(root/"complete.json")["files"]
    primary=[]
    for k in ("weeks","events"):
        p=root/f"{phase}_{k}.parquet"
        assert sha(p)==receipts[p.name]
        primary.append(pd.read_parquet(p,filters=[("arm","=","S_DIRECT90")]).assign(arm="S"))
    books={"S":[tuple(primary)]}
    trace=[]
    if rules:
        dates=pd.DatetimeIndex(sorted(primary[0].date.unique()))
        frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=dates))
        raw=pure.incumbent(phase,"S")[1]
        exposure={d:.9*g.set_index("symbol").desired.sort_index() for d,g in raw.groupby("date")}
        daily.OUT=BASE
        d=daily.get_panel()
        ids=pd.Index(d["names"])
        ix=pd.DatetimeIndex(d["dates"]).searchsorted(dates,side="right")-1
        for k in rules:
            nets=[]
            for s in SEEDS:
                key=f"{k}_{s}"
                p=OUT/(key+".pt")
                assert sha(p)==pure.read(OUT/"fit.json")[key]["weights"]
                m=Context(k).eval()
                m.load_state_dict(torch.load(p,weights_only=True)["net"])
                nets.append(m)
            plans={}
            with torch.inference_mode():
                for day,j in zip(dates,ix):
                    b=exposure.get(day,pd.Series(dtype=float))
                    result=b.copy()
                    names=ids.get_indexer(b.index)
                    assert min(names,default=0)>=0
                    x=torch.from_numpy(d["x"][(j+OFF)[:,None],names].transpose(1,0,2).copy())
                    valid=(x[:,:,-1].mean(1)>=.75)&x[:,-1,-1].bool()
                    if valid.sum()>=2:
                        score=torch.stack([m(x[valid][None])[0] for m in nets]).mean(0)
                        anchor=torch.from_numpy(b.to_numpy()[valid.numpy()])
                        result.loc[b.index[valid.numpy()]]=allocate(score,anchor).numpy()
                    assert np.isclose(b.sum(),result.sum(),rtol=0,atol=1e-12)
                    plans[day]={(-1,n):w for n,w in result.items()}
                    trace.extend((day,k,n,w) for n,w in result.items())
            books["S"].append(study.ledger(OUT,phase,"S_"+k,frame,schedule,plans))
    save(OUT/(phase+"_orders.parquet"),lambda p:pd.DataFrame(trace,columns=["date","rule","symbol","desired"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    torch.manual_seed(42)
    x=torch.randn(2,5,daily.WINDOW,7)
    i=torch.tensor([2,4,0,1,3])
    for mode in MODES:
        m=Context(mode)
        m.out.weight.data.normal_(std=.1)
        torch.testing.assert_close(m(x[:,i]),m(x)[:,i])
        a=allocate(m(x),torch.full((2,5),.72/5))
        torch.testing.assert_close(a.sum(-1),torch.full((2,),.72))
    w=torch.tensor([[.4,.32],[.36,.36]],requires_grad=True)
    r=torch.tensor([[.10,-.03],[.02,.01]])
    names=torch.tensor([[0,1],[0,2]])
    actual=path(w,r,names,[7.,7.])
    first=-(.4*.10-.32*.03)-.003*.72-.72*.12*7/365
    next_turn=abs(.36-.4*1.10/(1+first))+.36+.32*.97/(1+first)
    second=-(.36*.02+.36*.01)-.003*next_turn-.72*.12*7/365
    torch.testing.assert_close(actual,torch.tensor([first,second]))
    actual.mean().backward()
    assert w.grad.isfinite().all()
    pure.dump(OUT/"ready.json",dict(permutation_invariant=True,exact_borrow_clock=True,differentiable_drift=True))


def publish():
    p=BASE/"source"
    deps=[p/n for n in ("run_pure_daily_backbone.py","pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[OOF,daily.LABELS,*pure.inputs(),*[BASE/n for n in ("panel.npz","data.json","fit.json","S_CONV_LIST_42.pt","S_CONV_LIST_43.pt")],
           CONTROL/"complete.json",*[CONTROL/f"{ph}_{kind}.parquet" for ph in ("validation","test") for kind in ("weeks","events")]]
    jobs={"preflight":["ready.json"]}
    for mode in MODES:
        for seed in SEEDS:
            k=f"{mode}_{seed}";jobs[k]=[k+".pt",k+".json"]
    jobs.update(lock=["fit.json"],validation=["selection.json","validation_orders.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_short_context_training","a001",Path(__file__),ROOT/"docs/research_20261204_pure_short_context_training_protocol.md",
                  deps,files,jobs,prerequisite="pure_backbone_execution_a002_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    elif a=="lock":
        pure.dump(OUT/"fit.json",{f"{k}_{s}":pure.read(OUT/f"{k}_{s}.json") for k in MODES for s in SEEDS})
    elif a in ("validation","history"):
        evaluate("test" if a=="history" else a)
    else:
        train(a)

