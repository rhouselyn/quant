"""Fine tune a pure-long stock backbone through actual capital and turnover arithmetic."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import pure_sleeve_study as pure
import run_pure_daily_backbone as daily
import run_pure_long_persistence as stocknet
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PRE=ROOT/"outputs/pure_long_persistence_v1/a001"
OOF=ROOT/"outputs/tail_rerank_v1/oof_source.parquet"
BASE=ROOT/"outputs/pure_daily_backbone_v1/a001"
MODES=("STOCK","LOG","TAIL")
SEEDS=(42,43)
SPAN=6
OFFSETS=np.arange(-31,1)


def weights(score):
    centered=score-score.mean(-1,keepdim=True)
    return (1+.5*torch.tanh(centered/.65)).div((1+.5*torch.tanh(centered/.65)).sum(-1,keepdim=True))


def net_path(w,r,names,fee):
    outcomes=[]
    previous=torch.zeros_like(w[0])
    for i in range(len(w)):
        if i==0:
            total=w[i].sum()
        else:
            mask=(names[i,:,None]==names[i-1,None,:]).to(w.dtype)
            shared=mask@previous
            removed=previous*(1-mask.sum(0))
            total=(w[i]-shared).abs().sum()+removed.sum()
        net=(w[i]*r[i]).sum()-fee*total
        outcomes.append(net)
        previous=w[i]*(1+r[i])/(1+net)
    return torch.stack(outcomes)


def blocks(cache):
    f=pd.read_parquet(OOF,columns=["date","symbol","score","decision_at","fold_cutoff"])
    assert f.fold_cutoff.le(f.decision_at).all()
    q=pd.read_parquet(daily.LABELS,columns=["date","symbol","valid","ret","entry_at","exit_at","label_available_at"])
    q=q[q.valid&q.exit_at.gt(q.entry_at)&q.label_available_at.ge(q.exit_at)&q.label_available_at.lt(daily.CUTOFF)]
    f=f.merge(q,on=["date","symbol"],validate="one_to_one")
    ol=pd.DatetimeIndex(cache["dates"])
    symbols=pd.Index(cache["names"])
    sets=[]
    for d,g in f.groupby("date"):
        i=ol.searchsorted(d,side="right")-1
        ids=symbols.get_indexer(g.symbol)
        assert min(ids)>=0
        ok=(cache["x"][i+OFFSETS,:,:][:,ids,-1].mean(0)>=.75)&cache["x"][i,ids,-1].astype(bool)
        t=g[ok&np.isfinite(g.score)].sort_values(["score","symbol"],ascending=[False,True]).head(20)
        if len(t)==20:
            sets.append((t.entry_at.iloc[0],t.exit_at.iloc[0],i,symbols.get_indexer(t.symbol),np.expm1(t.ret.to_numpy()).clip(-.4,.4)))
    windows=[sets[j:j+SPAN] for j in range(len(sets)-SPAN+1) if all(
        sets[i][1]==sets[i+1][0] for i in range(j,j+SPAN-1))]
    assert len(windows)>300
    return windows


def train(key):
    mode,num=key.split("_");seed=int(num)
    cache=stocknet.get_cache()
    sample=blocks(cache)
    model=stocknet.Retainer()
    start=PRE/f"ONE_{seed}.pt"
    assert sha(start)==pure.read(PRE/"fit.json")[f"ONE_{seed}"]["weights"]
    model.load_state_dict(torch.load(start,weights_only=True)["net"])
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.01)
    p=OUT/(key+".pt");begin=0
    if p.exists():
        a=torch.load(p,weights_only=True)
        model.load_state_dict(a["net"]);opt.load_state_dict(a["opt"]);begin=a["step"]
    for step in range(begin,400):
        rng=np.random.default_rng(seed*1000+step)
        loss=0.
        for j in rng.integers(len(sample),size=2):
            passage=sample[j]
            names=torch.from_numpy(np.stack([a[3] for a in passage]))
            r=torch.tensor(np.stack([a[4] for a in passage]),dtype=torch.float32)
            vec=np.concatenate([cache["x"][(a[2]+OFFSETS)[:,None],a[3]].transpose(1,0,2) for a in passage])
            score=model(torch.from_numpy(vec))[:,0].reshape(SPAN,20)
            w=weights(score)
            y=(r-r.mean(1,keepdim=True))*100
            loss+=.22*F.huber_loss(score,y,delta=2.)
            if mode!="STOCK":
                ret=net_path(w,r,names,.003)
                alpha=(torch.log1p(ret)-torch.log1p(net_path(torch.full_like(w,.05),r,names,.003)))*100
                loss-=alpha.mean()
                if mode=="TAIL":
                    loss+=.4*F.relu(-alpha).topk(2).values.mean()
        loss=loss/2
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();nn_clip=torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        assert torch.isfinite(nn_clip)
        if (step+1)%80==0:
            save(p,lambda f:torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),step=step+1),f))
            print(key,step+1,float(loss.detach()),flush=True)
    pure.dump(OUT/(key+".json"),dict(weights=sha(p),windows=len(sample),steps=400))


def evaluate(phase):
    if phase=="validation":
        rules=MODES
    else:
        r=pure.read(OUT/"selection.json")
        assert r["fit"]==sha(OUT/"fit.json") and r["metrics"]==sha(OUT/"validation_metrics.csv")
        rules=[r["selected"]["L"]] if r["selected"]["L"] else []
    ref=pure.incumbent(phase,"L")
    days=pd.DatetimeIndex(sorted(ref[0].date.unique()))
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    daily.OUT=OUT
    anchor=daily.long_reference(phase,days,frame,schedule)
    assembly={"L":[anchor]}
    records=[]
    if rules:
        pack=stocknet.get_cache()
        symbols=pd.Index(pack["names"])
        positions=pd.DatetimeIndex(pack["dates"]).searchsorted(days,side="right")-1
        base={d:dict(zip(g.symbol,g.desired)) for d,g in anchor[1].groupby("date")}
        for mode in rules:
            net=[]
            for seed in SEEDS:
                k=f"{mode}_{seed}"
                p=OUT/(k+".pt")
                assert sha(p)==pure.read(OUT/"fit.json")[k]["weights"]
                model=stocknet.Retainer().eval()
                model.load_state_dict(torch.load(p,weights_only=True)["net"])
                net.append(model)
            order={}
            with torch.inference_mode():
                for d,i in zip(days,positions):
                    b=pd.Series(base[d],dtype=float).sort_index()
                    ids=symbols.get_indexer(b.index);assert min(ids)>=0
                    x=torch.from_numpy(pack["x"][(i+OFFSETS)[:,None],ids].transpose(1,0,2).copy())
                    usable=(x[:,:,-1].mean(1)>=.75)&x[:,-1,-1].bool()
                    target=b.copy()
                    if usable.sum()>=2:
                        v=torch.stack([m(x[usable])[:,0] for m in net]).mean(0)
                        part=weights(v).double().numpy()
                        part/=part.sum()
                        target.iloc[np.flatnonzero(usable.numpy())]=part*b[usable.numpy()].sum()
                    assert np.isclose(target.sum(),b.sum())
                    order[d]={(1,s):w for s,w in target.items()}
                    records.extend((d,mode,n,w) for n,w in target.items())
            assembly["L"].append(study.ledger(OUT,phase,"L_"+mode,frame,schedule,order))
    save(OUT/(phase+"_orders.parquet"),lambda p:pd.DataFrame(records,columns=["date","rule","symbol","desired"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,assembly)


def preflight():
    x=torch.tensor([[.6,.4],[.55,.45]],requires_grad=True)
    r=torch.tensor([[.10,-.05],[.02,.01]])
    ids=torch.tensor([[0,1],[0,2]])
    got=net_path(x,r,ids,.003)
    first=.6*.10-.4*.05-.003
    turnover=abs(.55-.60*1.10/(1+first))+.45+.40*.95/(1+first)
    np.testing.assert_allclose(got.detach(),[first,.55*.02+.45*.01-.003*turnover],atol=1e-8)
    got.sum().backward()
    assert x.grad.isfinite().all()
    assert pure.read(PRE/"complete.json")["selected"]=={"L":None}
    pure.dump(OUT/"ready.json",dict(filled_proxy=True,pressure_fee_turnover_grad=True,continues_previous_daily_stock_encoder=True))


def publish():
    src=PRE/"source"
    deps=[src/k for k in ("run_pure_long_persistence.py","run_pure_daily_backbone.py","pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[OOF,daily.LABELS,daily.PAIR43,*pure.inputs(),BASE/"panel.npz",BASE/"data.json",
           *[PRE/k for k in ("fit.json","complete.json","ONE_42.pt","ONE_43.pt")],
           *[daily.RANKS/r/"ranks.parquet" for r in ("validation","test")]]
    stages={"preflight":["ready.json"]}
    for mode in MODES:
        for seed in SEEDS:
            k=f"{mode}_{seed}";stages[k]=[k+".pt",k+".json"]
    stages.update(lock=["fit.json"],validation=["selection.json","validation_orders.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_long_net_training","a001",Path(__file__),ROOT/"docs/research_20261204_pure_long_net_training_protocol.md",
                  deps,files,stages,prerequisite="pure_long_persistence_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("publish","preflight"):
        {"publish":publish,"preflight":preflight}[a]()
    elif a=="lock":
        pure.dump(OUT/"fit.json",{f"{m}_{s}":pure.read(OUT/f"{m}_{s}.json") for m in MODES for s in SEEDS})
    elif a in ("validation","history"):
        evaluate("test" if a=="history" else a)
    else:
        train(a)

