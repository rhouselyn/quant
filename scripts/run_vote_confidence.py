"""Combine all three frozen head widths and map model disagreement to capital."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
WIDTH = ROOT / "outputs/bce_width_only_v1"
VECTORS = ROOT / "outputs/bce_old_roster_vectors_v1"
FULL = ROOT / "outputs/direction_head_v1/a001"
WIDTHS = (32,48,64)
SEEDS = (42,43,44)
ARMS = ("BASE","SPLIT","VOTE","BLEND","CAL","HALF_CAL")


def dump(name, value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def path_for(width,seed):
    if width==32: return ROOT / f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt"
    if width==48: return WIDTH / f"N473_W48_B100_fixed5_f10_s{seed}.pt"
    return ROOT / f"outputs/bce_learning_curve_v1/N473_W64_B100_fixed5_f10_s{seed}.pt"


class WidthHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.proj=nn.Linear(129,width)
        self.norm=nn.LayerNorm(width)
        self.ffn=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.final_norm=nn.LayerNorm(width)
        self.output=nn.Linear(2*width,1)

    def forward(self,x):
        long,short=self.proj(x).split((40,10),dim=1)
        pooled=self.norm(torch.stack((long.mean(1),short.mean(1)),dim=1))
        return self.output(self.final_norm(pooled+self.ffn(pooled)).flatten(1)).flatten()


def matrix(phase):
    dates=json.loads((VECTORS/"dates.json").read_text())
    days=study.calendar("validation").dropna().index if phase=="validation" else pd.DatetimeIndex(dates[phase])
    p=np.zeros((len(days),3,3))
    target=None
    for j,s in enumerate(SEEDS):
        if phase=="validation":
            x=torch.load(FULL/f"val_{s}.pt",weights_only=True)
        else:
            with np.load(VECTORS/f"old_s{s}_data.npz") as f:
                x=torch.from_numpy(f["base" if phase=="train" else "hx"])
                if phase=="train":
                    y=f["y"]>0
                    if target is not None: np.testing.assert_array_equal(y,target)
                    target=y
        for i,width in enumerate(WIDTHS):
            cp=torch.load(path_for(width,s),map_location="cpu",weights_only=True)
            net=WidthHead(width).eval()
            net.load_state_dict(cp["state"])
            with torch.inference_mode():
                p[:,i,j]=net((x-cp["mu"])/cp["sd"]).numpy()
    if phase!="train":
        orig=study.calendar(phase).dropna()
        np.testing.assert_array_equal(days,orig.index)
        np.testing.assert_allclose(p[:,0].mean(1),orig,rtol=0,atol=2.e-6)
        archival=pd.read_csv(WIDTH/f"{phase}_logits.csv",parse_dates=["date"]).set_index("date")
        idx=days.get_indexer(archival.index)
        assert (idx>=0).all() and len(idx)==(123 if phase=="validation" else 295)
        for i,width in enumerate(WIDTHS[1:],start=1):
            np.testing.assert_allclose(p[idx,i,:].mean(1),archival[f"W{width}_fixed5"],rtol=0,atol=2.e-6)
    return days,p,target


def features(p):
    return np.column_stack([p.mean(2),p.std(2),(p>0).mean((1,2))])


def side_shares(arm,h,prob,limits):
    widths=h.mean(1)>0
    orig=bool(widths[0])
    base=np.array([float(orig),float(not orig)])
    if arm=="BASE": return base
    if arm=="SPLIT": return base*(.75+.25*((h>0)==orig).mean())
    majority=widths.mean()>.5
    if arm=="VOTE":
        return np.array([majority,not majority],float)*(1. if len(set(widths))==1 else .75)
    if arm=="BLEND":
        return np.array([widths.mean(),1-widths.mean()])
    cal=(base*.75 if limits[0]<=prob<=limits[1] else np.array([prob>.5,prob<=.5],float))
    return .5*(base+cal) if arm=="HALF_CAL" else cal


def orders(longs, shorts, shares):
    net={s:shares[0]/20 for s in longs if shares[0]}
    for s in shorts if shares[1] else ():
        net[s]=net.get(s,0.)-shares[1]/10
    return {(1 if v>0 else -1,s):abs(v) for s,v in net.items() if abs(v)>1.e-15}


def preflight():
    ref=json.loads((FULL/"ready.json").read_text())["arrays"]
    for s in SEEDS: assert sha(FULL/f"val_{s}.pt")==ref[str(s)]
    inventory=pd.read_csv(WIDTH/"reuse_inventory.csv")
    for r in inventory.query("width==64 and suffix=='fixed5'").itertuples():
        assert path_for(64,r.seed)==Path(r.path) and sha(Path(r.path))==r.sha256
    days,p,_=matrix("validation")
    assert len(days)==140 and np.isfinite(p).all()
    assert orders(["x"],["x"],[2/3,1/3])=={}
    for arm in ARMS:
        for h in p[:10]:
            a=side_shares(arm,h,.45,(.4,.6))
            assert (a>=0).all() and a.sum()<=1+1.e-12
    dump("ready.json",dict(verified_validation=True,netted=True))


def train():
    days,p,y=matrix("train")
    x=features(p);mu=x.mean(0);sd=np.maximum(x.std(0),1.e-8)
    z=(x-mu)/sd
    clf=LogisticRegression(C=.1,max_iter=500,random_state=42).fit(z,y)
    probabilities=clf.predict_proba(z)[:,1]
    save(OUT/"training.parquet",lambda f:pd.DataFrame(x,index=days).assign(y=y,probability=probabilities).rename(columns=str).to_parquet(f))
    dump("fit.json",dict(weeks=len(days),mu=mu.tolist(),sd=sd.tolist(),coef=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]),
                         limits=np.quantile(probabilities,[.4,.6]).tolist(),heads={str(path_for(w,s)):sha(path_for(w,s)) for w in WIDTHS for s in SEEDS}))


def evaluate(phase):
    sig=study.calendar(phase)
    frame,schedule,names=study.phase_inputs(phase,sig)
    arms=study.phase_arms(OUT,phase,ARMS)
    fit=json.loads((OUT/"fit.json").read_text())
    for name,digest in fit["heads"].items(): assert sha(Path(name))==digest
    if len(arms)>1:
        days,p,_=matrix(phase)
        z=(features(p)-fit["mu"])/fit["sd"]
        prob=1/(1+np.exp(-np.clip(z@fit["coef"]+fit["bias"],-40,40)))
        idx=dict(zip(days,range(len(days))))
        save(OUT/f"{phase}_votes.csv",lambda f:pd.DataFrame(p.mean(2),columns=["w32","w48","w64"],index=days)
             .assign(long_votes=(p>0).sum((1,2)),cal=prob).to_csv(f))
    pairs=[]
    for arm in arms:
        plan={}
        for day,value in sig.items():
            if pd.isna(value):
                plan[day]={}
                continue
            if arm=="BASE":
                a=[float(value>0),float(value<=0)]
            else:
                i=idx[day]
                a=side_shares(arm,p[i],prob[i],fit["limits"])
            plan[day]=orders(names[day,"long"][:20],names[day,"short"][:10],a)
        pairs.append(study.ledger(OUT,phase,arm,frame,schedule,plan))
    study.finish(OUT,phase,arms,pairs)


def publish(attempt):
    src=ROOT/"outputs/cross_rank_expert_v1/a001/source"
    deps=[src/"rank_risk_parent.py",src/"run_cross_rank_expert.py"]
    inputs=[WIDTH/f for f in ("validation_logits.csv","test_logits.csv","reuse_inventory.csv","validation_lock.json")]
    inputs += [VECTORS/"dates.json",FULL/"ready.json",*[VECTORS/f"old_s{s}_data.npz" for s in SEEDS],
               *[FULL/f"val_{s}.pt" for s in SEEDS],*[path_for(w,s) for w in WIDTHS for s in SEEDS]]
    study.publish("vote_confidence",attempt,Path(__file__),ROOT/"docs/research_20261202_vote_confidence_protocol.md",deps,inputs,
                  {"preflight":["ready.json"],"train":["fit.json","training.parquet"],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]})


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish": publish(sys.argv[2])
    else: {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
