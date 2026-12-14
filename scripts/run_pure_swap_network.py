"""Learn a fee-aware comparison between a proposed stock and the position it replaces."""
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

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
SOURCE = ROOT/"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet"
FEATURES = ("ret1","ret2","ret5","ret10","ret20","ret60","oc","hl","close_pos","vol5","vol20","vol60",
            "mom5","mom20","mom60","vchg","volume_z5","volume_z20","volume_z60","range5","range20","range60","amount_z20","amount")
RULES = ("SMOOTH","MEAN","COST","TAIL","VOTE")
SEEDS = (42,43)


def observations(frame,side):
    f=frame.copy()
    f=f[np.isfinite(f.score_long)&np.isfinite(f.score_short)]
    if side=="S":
        liquid=f.amount.where(f.amount.gt(0)).groupby(f.date).rank(pct=True).gt(.6)
        f=f[liquid&f.short_ok].copy()
    a=f[list(FEATURES)].replace([np.inf,-np.inf],np.nan)
    ranks=a.groupby(f.date).rank(pct=True).sub(.5).mul(2).fillna(0.)
    return f,ranks.to_numpy(dtype="float32")


class Comparator(nn.Module):
    def __init__(self):
        super().__init__()
        k=len(FEATURES)
        self.gain=nn.Parameter(torch.empty(4,k).bernoulli_(.5).mul_(2).sub_(1))
        self.shift=nn.Parameter(torch.zeros(4,k))
        self.encode=nn.Sequential(nn.Linear(k,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,48),nn.GELU())
        self.context=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,48),nn.Tanh())
        self.payoff=nn.Linear(48,3,bias=False)
        self.neutral=nn.Linear(48,1)

    def encode_stock(self,x):
        return self.encode(x[:,None,:]*self.gain+self.shift)

    def forward(self,challenger,holder):
        a,b=self.encode_stock(challenger),self.encode_stock(holder)
        avg=(a+b)*.5
        context=self.context(torch.cat([avg,a*b],dim=-1))
        mean,tail,log_odds=self.payoff((a-b)*(1+context)).unbind(-1)
        neutral=self.neutral(avg).squeeze(-1)
        return mean,tail,torch.stack([-log_odds,neutral,log_odds],dim=-1)


def training_panels(side):
    sign=1 if side=="L" else -1
    target="long_r" if sign==1 else "short_r"
    f=pd.read_parquet(SOURCE)
    assert (pd.to_datetime(f.fold_cutoff,utc=True)<=pd.to_datetime(f.decision_at,utc=True)).all()
    f,x=observations(f,side)
    known=pd.to_datetime(f.label_available_at,utc=True).lt(pd.Timestamp("2018",tz="Asia/Shanghai"))
    ok=known&np.isfinite(f[target])&np.isfinite(f.encoder_score)
    x=x[ok.to_numpy()]
    f=f[ok].reset_index(drop=True)
    y=torch.from_numpy((sign*100*f[target]).to_numpy(dtype="float32"))
    sets=[]
    for _,g in f.groupby("date"):
        ix=g.sort_values(["encoder_score","symbol"],ascending=[sign<0,True]).index.to_numpy()
        if len(ix)>=24:
            sets.append((ix,ix[:max(12,len(ix)//3)]))
    assert len(sets)>300
    return torch.from_numpy(x),y,sets


def train(side,seed):
    x,y,sets=training_panels(side)
    torch.manual_seed(seed)
    net=Comparator()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    path=OUT/f"{side}{seed}.pt"
    start=0
    if path.exists():
        ck=torch.load(path,weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start=ck["step"]
    for step in range(start,600):
        rng=np.random.default_rng(seed+step*100)
        ia,ib=[],[]
        for day in rng.integers(len(sets),size=8):
            broad,near=sets[day]
            left,right=rng.choice(near,48),np.r_[rng.choice(near,32),rng.choice(broad,16)]
            diff=left!=right
            ia.extend(left[diff]);ib.extend(right[diff])
        mean,tail,logits=net(x[ia],x[ib])
        payoff=(y[ia]-y[ib])[:,None].expand_as(mean)
        bad=(F.relu(-y[ia]-5)-F.relu(-y[ib]-5))[:,None].expand_as(tail)
        cls=(payoff>-.6).long()+(payoff>.6).long()
        loss=(F.huber_loss(mean,payoff,delta=4.)+.4*F.huber_loss(tail,bad,delta=2.)
              +F.cross_entropy(logits.reshape(-1,3),cls.reshape(-1)))
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if (step+1)%100==0:
            save(path,lambda p:torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),step=step+1),p))
            print(side,seed,step+1,float(loss.detach()),flush=True)
    pure.dump(OUT/f"{side}{seed}.json",dict(weights=sha(path),weeks=len(sets),stocks=len(x),seed=seed,steps=600))


def predict(models,x,inc,dec):
    p=np.repeat(np.arange(len(inc)),len(dec))
    q=np.tile(np.arange(len(dec)),len(inc))
    a=torch.from_numpy(x.loc[np.asarray(inc)[p]].to_numpy(dtype="float32"))
    b=torch.from_numpy(x.loc[np.asarray(dec)[q]].to_numpy(dtype="float32"))
    preds=[]
    with torch.no_grad():
        for net in models:
            m,t,z=net(a,b)
            prob=z.softmax(-1)
            preds.append(torch.stack((m,t,prob[:,:,2]-prob[:,:,0]),dim=-1).mean(1).numpy())
    return np.mean(preds,axis=0).reshape(len(inc),len(dec),3)


def orders(original,old,previous_base,x,models,rule):
    weights=dict(original)
    # Keep only last week's observable, filled stocks that were also requested last week.
    # An unchanged raw target can be increased or reduced by the proposal.
    fresh={s:v-old.get(s,0.) for s,v in original.items() if s in x.index and v-old.get(s,0.)>1e-10}
    released={s:min(v,previous_base.get(s,0.))-original.get(s,0.) for s,v in old.items() if s in x.index}
    released={s:v for s,v in released.items() if v>1e-10}
    if not fresh or not released:
        return weights,[]
    inc,dec=sorted(fresh),sorted(released)
    pred=predict(models,x,inc,dec)
    limit=.5*min(sum(fresh.values()),sum(released.values()))
    if rule=="SMOOTH":
        retained=limit*np.outer([fresh[s] for s in inc],[released[h] for h in dec])/(sum(fresh.values())*sum(released.values()))
        trace=[]
        for i,s in enumerate(inc):
            for j,h in enumerate(dec):
                qty=retained[i,j]
                weights[s]-=qty
                weights[h]=weights.get(h,0.)+qty
                trace.append((s,h,*pred[i,j],qty))
        assert np.isclose(sum(weights.values()),sum(original.values()))
        return {s:v for s,v in weights.items() if v>1e-12},trace
    pair=[]
    for i,s in enumerate(inc):
        for j,h in enumerate(dec):
            mean,tail,prob=pred[i,j]
            score={"MEAN":mean,"COST":mean-.60,"TAIL":mean-.5*tail-.60,"VOTE":prob}[rule]
            pair.append((float(score),s,h,float(mean),float(tail),float(prob)))
    # Every retained unit replaces an equal amount of a funded new position.
    trace=[]
    for score,s,h,mean,tail,prob in sorted(pair):
        if score>=0 or limit<1e-10:
            break
        qty=min(fresh[s],released[h],limit)
        if qty<1e-10:
            continue
        weights[s]-=qty
        weights[h]=weights.get(h,0.)+qty
        fresh[s]-=qty
        released[h]-=qty
        limit-=qty
        trace.append((s,h,mean,tail,prob,qty))
    assert min(weights.values())>=-1e-10 and np.isclose(sum(weights.values()),sum(original.values()))
    return {s:v for s,v in weights.items() if v>1e-12},trace


def evaluate(phase):
    selected=pure.requested(OUT,phase,RULES)
    base={s:pure.incumbent(phase,s) for s in selected}
    days=pd.DatetimeIndex(base["L"][0].date.unique()).sort_values()
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    by_side={s:[b] for s,b in base.items()}
    trace=[]
    for side,ks in selected.items():
        if not ks:
            continue
        sign,prefix=(1,"long") if side=="L" else (-1,"short")
        f,x=observations(frame,side)
        vectors={d:g.droplevel("date") for d,g in pd.DataFrame(x,index=pd.MultiIndex.from_frame(f[["date","symbol"]])).groupby(level="date")}
        # Individual entry fills from last week's opening are observable at this week's close.
        entries=frame.set_index(["date","symbol"])[prefix+"_entry"].to_dict()
        targets={d:g.set_index("symbol").desired.to_dict() for d,g in base[side][1].groupby("date")}
        models=[]
        for seed in SEEDS:
            path=OUT/f"{side}{seed}.pt"
            assert sha(path)==pure.read(OUT/"fit.json")[side+str(seed)]["weights"]
            net=Comparator().eval()
            net.load_state_dict(torch.load(path,weights_only=True)["model"])
            models.append(net)
        for k in ks:
            old,prior,plans={},{},{}
            for i,d in enumerate(days):
                original=targets.get(d,{})
                held={s:v for s,v in old.items() if i and entries.get((days[i-1],s),False)}
                if d in vectors:
                    w,rows=orders(original,held,prior,vectors[d],models,k)
                else:
                    w,rows=dict(original),[]
                trace.extend((d,side,k,*row) for row in rows)
                plans[d]={(sign,s):v for s,v in w.items()}
                old,prior=w,original
            by_side[side].append(study.ledger(OUT,phase,side+"_"+k,frame,schedule,plans))
    cols=["date","side","rule","challenger","retained","payoff_gap_pp","adverse_gap_pp","win_minus_loss","retained_weight"]
    save(OUT/f"{phase}_swaps.parquet",lambda p:pd.DataFrame(trace,columns=cols).to_parquet(p,index=False))
    pure.finish(OUT,phase,by_side)


def preflight():
    torch.manual_seed(42)
    net=Comparator()
    a,b=torch.randn(9,len(FEATURES)),torch.randn(9,len(FEATURES))
    m,t,z=net(a,b)
    n,u,v=net(b,a)
    torch.testing.assert_close(m,-n)
    torch.testing.assert_close(t,-u)
    torch.testing.assert_close(z,v.flip(-1))
    x=pd.DataFrame(a[:2].numpy(),index=["new","old"])
    for k in RULES:
        w,rows=orders({"new":.8},{"old":.8},{"old":.8},x,[net],k)
        assert np.isclose(sum(w.values()),.8) and w.get("old",0.)<=.4+1e-10
        blocked,_=orders({"new":.8},{"old":.8},{"old":.8},x.loc[["new"]],[net],k)
        assert blocked=={"new":.8}
    pure.dump(OUT/"ready.json",dict(swap_antisymmetry=True,cash_conserved=True,eligibility_check=True))


def publish():
    deps=[ROOT/"scripts"/n for n in ("pure_sleeve_study.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    stages={"preflight":["ready.json"]}
    for s in ("L","S"):
        for seed in SEEDS:
            k=s+str(seed)
            stages[k]=[k+".pt",k+".json"]
    stages.update(lock=["fit.json"],validation=["selection.json","validation_swaps.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_swap_network","a001",Path(__file__),ROOT/"docs/research_20261204_pure_swap_network_protocol.md",
                  deps,[SOURCE,*pure.inputs()],stages,prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    action=sys.argv[1]
    if action in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[action]()
    elif action=="lock":
        pure.dump(OUT/"fit.json",{s+str(i):pure.read(OUT/f"{s}{i}.json") for s in ("L","S") for i in SEEDS})
    elif action in ("history","validation"):
        evaluate("test" if action=="history" else action)
    else:
        train(action[0],int(action[1:]))
