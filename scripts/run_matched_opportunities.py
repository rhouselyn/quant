"""Choose between twenty matched pairs of actual opportunities inside each native account."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
FACTORS=["ret1","ret5","ret20","vol20","amount_z20"]
POLICIES=("GLOBAL","PAIR","BAL","RANK")
DIAG=("HALF","ORACLE_GLOBAL","ORACLE_PAIR","ORACLE_BAL")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def match(ls,ss,chars):
    left=ls+[None]*(20-len(ls));right=list(np.repeat(ss,2))+[None]*(20-2*len(ss))
    def a(names):
        return chars.reindex(names).fillna(.5).to_numpy()
    cost=((a(left)[:,None,:]-a(right)[None,:,:])**2).sum(2)
    cost+=3*(np.array([s is None for s in left])[:,None]!=np.array([s is None for s in right])[None,:])
    ix,iy=linear_sum_assignment(cost);assert np.array_equal(ix,np.arange(20))
    return left,[right[i] for i in iy]


def collect(seed,context,frame,labels=None):
    days,_,books,_=native.extract(seed,context)
    market=[];local=[];cases=[];y=[];usable=[]
    groups={d:g.droplevel(0) for d,g in frame.groupby(level=0)}
    label_groups={d:g.droplevel(0) for d,g in labels.groupby(level=0)} if labels is not None else {}
    for d,(ls,ss) in zip(days,books):
        g=groups[d];obs=g.loc[g.observed];ranks=obs[[*FACTORS,"amount"]].rank(pct=True)
        left,right=match(ls,ss,ranks[["vol20","amount"]])
        market.append(np.concatenate([obs.reindex(names)[FACTORS[:4]].mean().to_numpy() for names in (ls,ss,obs.index)]))
        local.append(np.hstack([ranks[FACTORS].reindex(names).fillna(.5).to_numpy() for names in (left,right)]))
        cases.append((left,right))
        if labels is not None:
            l=label_groups.get(d,pd.Series(dtype=float))
            a,b=[l.reindex(ns).to_numpy() for ns in (left,right)]
            usable.append(np.isfinite(a).sum()>=16 and np.isfinite(b).sum()>=16)
            y.append(100*(np.nan_to_num(a)+np.nan_to_num(b)))
    return days,np.array(market),np.array(local),cases,np.asarray(y),np.asarray(usable,dtype=bool)


def scaling(a):
    q,m,t=np.nanpercentile(a.reshape(-1,a.shape[-1]),[25,50,75],axis=0)
    assert np.isfinite(m).all()
    return dict(m=m.tolist(),s=np.maximum(t-q,1e-5).tolist())


def design(a,m):
    z=np.nan_to_num(np.clip((a-m["m"])/m["s"],-4,4))
    return torch.tensor(np.concatenate([z,z.clip(min=0)],axis=-1),dtype=torch.float32)


def centered(x):
    return x-x.mean(-1,keepdim=True)


class Opportunity(nn.Module):
    def __init__(self,g,p):
        super().__init__()
        self.week=nn.Linear(g,1);self.pairs=nn.Linear(p,1,bias=False);self.rank=nn.Linear(p,1,bias=False)

    def forward(self,g,p):
        return self.week(g),centered(self.pairs(p).squeeze(-1)),centered(self.rank(p).squeeze(-1))


def fit(g,p,y,temp,seed,path,n):
    torch.manual_seed(seed);model=Opportunity(g.shape[-1],p.shape[-1]);opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    start=0
    if path.exists():
        cp=torch.load(path,weights_only=True);model.load_state_dict(cp["model"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    target=centered(y);probs=(target/temp).softmax(-1)
    for step in range(start+1,n+1):
        week,pairs,rank=model(g,p)
        loss=F.huber_loss(week,y.mean(-1,keepdim=True),delta=2)+F.huber_loss(pairs,target,delta=2)-(probs*rank.log_softmax(-1)).sum(-1).mean()
        assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step()
        if step%40==0 or step==n:
            save(path,lambda f:torch.save(dict(step=step,model=model.state_dict(),opt=opt.state_dict()),f))
    return model


def balanced(gap):
    w=np.zeros(len(gap));w[np.argsort(-gap,kind="stable")[:len(gap)//2]]=1
    return w


def preflight():
    f=pd.DataFrame([[0.,0.],[1.,1.],[.01,.01],[.99,.99]],index=list("abcd"))
    l,s=match(["a","b"],["c","d"],f);assert list(zip(l[:2],s[:2]))==[("a","c"),("b","d")]
    x=np.array([1.,3.,-1.,2.]);v=balanced(x);assert v.sum()==2 and v@x==5
    torch.manual_seed(7);g=torch.randn(8,4);p=torch.randn(8,20,4);y=torch.randn(8,20)
    one=fit(g,p,y,1.,42,OUT/"smoke.pt",6);part=OUT/"restart.pt"
    fit(g,p,y,1.,42,part,2);two=fit(g,p,y,1.,42,part,6)
    assert all(torch.equal(a,b) for a,b in zip(one.parameters(),two.parameters()))
    _,sub,rank=two(g,p);assert sub.mean(-1).abs().max()<1e-6 and rank.mean(-1).abs().max()<1e-6
    dump("ready.json",dict(pairing=True,budget=True,centering=True,resume=True))


def read_week(path):
    return pd.read_parquet(path,columns=[*prior.KEY,"amount","observed",*FACTORS]).set_index(prior.KEY).sort_index()


def train():
    frame=read_week(prior.TRAIN/"weekly.parquet");frame=frame.loc[frame.index.get_level_values("date")<"2018"]
    context=frame[["amount"]].copy();context["amount"]=context.amount.where(frame.observed);context["short_ok"]=True
    l=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=l.valid&np.isfinite(l.ret)&(l.decision_at<l.entry_at)&(l.entry_at<l.exit_at)&(l.exit_at<=l.label_available_at)&(l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    labels=np.expm1(l[ok].set_index(prior.KEY).ret);fitted={}
    for seed in native.SEEDS:
        days,g,p,_,y,valid=collect(seed,context,frame,labels)
        assert valid.sum()>600
        g,p,y=g[valid],p[valid],y[valid];gs,ps=scaling(g),scaling(p)
        temp=max(.1,float(np.median(abs(y-y.mean(1,keepdims=True)))))
        pt=OUT/f"head_{seed}.pt";fit(design(g,gs),design(p,ps),torch.tensor(y,dtype=torch.float32),temp,seed,pt,160)
        fitted[str(seed)]=dict(weekly=gs,pair=ps,temperature=temp,head=sha(pt),weeks=int(valid.sum()),dates=[str(x.date()) for x in days[valid]])
    dump("fit.json",dict(models=fitted,last_label=str(l.loc[ok,"label_available_at"].max())))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*POLICIES,*DIAG] if phase=="validation" else study.phase_arms(OUT,phase,POLICIES)
    frame,schedule,original=study.phase_inputs(phase,signal);plans={a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        weekly=read_week(prior.STANDARD/("validation" if phase=="validation" else "history")/"weekly.parquet")
        ctx=frame.set_index(prior.KEY)[["amount","short_ok"]];dayframes={d:f.set_index("symbol") for d,f in frame.groupby("date")}
        models=json.loads((OUT/"fit.json").read_text())["models"];log=[];actions=[]
        orders={a:{d:{} for d in signal.index} for a in arms[1:]}
        for seed in native.SEEDS:
            days,g,p,books,_,_=collect(seed,ctx,weekly)
            np.testing.assert_array_equal(days,signal.index)
            m=models[str(seed)];gt=design(g,m["weekly"]);pt=design(p,m["pair"]);path=OUT/f"head_{seed}.pt"
            assert sha(path)==m["head"];model=Opportunity(gt.shape[-1],pt.shape[-1]);model.load_state_dict(torch.load(path,weights_only=True)["model"])
            with torch.no_grad():global_gap,delta,rank=[v.numpy() for v in model(gt,pt)]
            for i,(d,(ls,ss)) in enumerate(zip(days,books)):
                f=dayframes[d];fee=f.borrow_days.iloc[0]*.0835/365
                carry=np.array([fee if n is not None else 0. for n in ss])
                gap=(global_gap[i,0]+delta[i])/100+carry;overall=global_gap[i,0]/100+carry.mean()
                if phase=="validation":
                    l=f.reindex(ls);s=f.reindex(ss)
                    oracle=l.long_r.where(l.long_entry.eq(True)).fillna(0).to_numpy()+(s.short_r.fillna(0)+fee).where(s.short_entry.eq(True)).fillna(0).to_numpy()
                for j,(l,s) in enumerate(zip(ls,ss)):
                    log.append(dict(date=d,seed=seed,slot=j,long=l,short=s,global_pct=global_gap[i,0],local_pct=delta[i,j],
                                    ranking=rank[i,j],borrow=carry[j],oracle_gap=oracle[j] if phase=="validation" else np.nan))
                for a in arms[1:]:
                    if a in ("BAL","RANK","ORACLE_BAL"):
                        w=balanced(rank[i] if a=="RANK" else (gap if a=="BAL" else oracle))
                    elif a=="PAIR":w=(gap>=0).astype(float)
                    elif a=="ORACLE_PAIR":w=(oracle>=0).astype(float)
                    elif a=="HALF":w=np.full(20,.5)
                    else:w=np.full(20,float((overall if a=="GLOBAL" else oracle.mean())>=0))
                    record=orders[a][d]
                    for j,(l,s) in enumerate(zip(ls,ss)):
                        if l is not None:record[l]=record.get(l,0.)+w[j]/60
                        if s is not None:record[s]=record.get(s,0.)-(1-w[j])/60
                    actions.append(dict(date=d,seed=seed,arm=a,long_slots=w.sum()))
        for a in orders:
            plans[a]={d:{(1 if v>0 else -1,n):abs(v) for n,v in ns.items() if abs(v)>1e-12} for d,ns in orders[a].items()}
        save(OUT/f"{phase}_pairs.parquet",lambda p:pd.DataFrame(log).to_parquet(p,index=False))
        save(OUT/f"{phase}_actions.csv",lambda p:pd.DataFrame(actions).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in POLICIES and prior.gate(t,a),prior.gate)


def publish(attempt):
    parent=ROOT/"outputs/native_sleeves_v1/a001";src=parent/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[Path(p) for p in json.loads((parent/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([prior.STANDARD/ph/"weekly.parquet" for ph in ("validation","history")])
    study.publish("matched_opportunities",attempt,Path(__file__),ROOT/"docs/research_20261203_matched_opportunities_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json",*[f"head_{s}.pt" for s in native.SEEDS]],
                  "validation":["selection.json","validation_pairs.parquet"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="native_sleeves_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
