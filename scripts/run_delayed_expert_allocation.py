"""Update allocations only after the corresponding shadow trades have settled."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_expert_consensus as consensus
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/expert_consensus_v1/a001"
SHADOW=("index","domestic","overseas","long","short")
ARMS=("WEALTH","CALIB","CALIB_HARD")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def allocations(frame,indices):
    choices=frame[list(SHADOW)].to_numpy(float)
    returns=frame[[n+"_return" for n in SHADOW]].to_numpy(float)
    design=np.column_stack([np.ones(len(frame)),2*choices[:,:3]-1])
    prior_beta=np.array([0.,1/3,1/3,1/3])
    records=[]
    for i in indices:
        mature=np.flatnonzero((frame.available < frame.decision.iloc[i]).to_numpy() & (np.arange(len(frame))<i))
        n=len(mature)
        w=np.ones(5)/5
        for r in returns[mature]:
            w=w*(1+r);w=w/w.sum()*(1-1/52)+1/(52*5)
        x=design[mature]
        weight=.5**(np.arange(n-1,-1,-1)/52)
        y=(returns[mature,3]-returns[mature,4])/.05
        beta=np.linalg.solve(26*np.eye(4)+x.T@(weight[:,None]*x),26*prior_beta + x.T@(weight*y))
        score=float(design[i]@beta)
        records.append(dict(date=frame.index[i],n_mature=n,latest=frame.available.iloc[mature].max() if n else pd.NaT,
                            WEALTH=float(w@choices[i]),CALIB=float((1+np.clip(score,-1,1))/2),CALIB_HARD=float(score>=0),
                            **dict(zip(["beta_bias","beta_index","beta_domestic","beta_overseas"],beta)),
                            **dict(zip(["weight_"+name for name in SHADOW],w))))
    return pd.DataFrame(records).set_index("date")


def preflight():
    days=pd.date_range("2017-12-01",periods=20,freq="W-FRI",tz="Asia/Shanghai")
    rng=np.random.default_rng(42)
    f=pd.DataFrame(index=days,data=dict(decision=days,available=days+pd.Timedelta(days=10)))
    for name in SHADOW:
        f[name]=rng.integers(0,2,len(f)); f[name+"_return"]=rng.normal(scale=.03,size=len(f))
    ids=list(range(len(f)))
    a=allocations(f,ids)
    changed=f.copy()
    changed.loc[changed.available>=days[10],[n+"_return" for n in SHADOW]]=.50
    pd.testing.assert_frame_equal(a.iloc[:11],allocations(changed,ids).iloc[:11])
    pd.testing.assert_frame_equal(a.iloc[8:],allocations(f,list(range(8,len(f)))))
    assert a.n_mature.iloc[1]==0 and a.n_mature.iloc[2]==1 and (a.latest.dropna()<a.latest.dropna().index).all()
    dump("fit.json",dict(prior_beta=[0,1/3,1/3,1/3],pseudoweeks=26,halflife=52,share_rate=1/52,causal_replay=True))


def basket(books,day,share):
    pos={(1,s):share/20 for s in books[day,"long"] if share}
    pos.update({(-1,s):(1-share)/10 for s in books[day,"short"] if share<1})
    return pos


def shadow(phase,signal,frame,schedule,experts):
    import rank_risk_parent as ledger
    hours=frame.groupby("date").borrow_days.first()
    scores=consensus.margins(phase,signal.index,experts,hours)
    f=pd.DataFrame(index=signal.index)
    f["decision"]=frame.groupby("date").decision_at.first()
    close=schedule.set_index("date").exit_at.dt.normalize()+pd.Timedelta(hours=18)
    f["available"]=pd.concat([close,frame.groupby("date").label_available_at.max()],axis=1).max(axis=1)
    assert f.available.notna().all() and (f.decision < f.available).all()
    for name in SHADOW:
        z=float(name=="long") if name in ("long","short") else scores[name+"_long"].ge(scores[name+"_short"]).astype(float)
        f[name]=z
        pos={day:basket(experts,day,share) for day,share in f[name].items()}
        def pick(g,*_):
            return pos[g.date.iloc[0]]
        weeks,_=ledger.replay(frame,schedule.date,(20,10,0.,0.),10,.0835,target_picker=pick)
        f[name+"_return"]=weeks.set_index("date").net
    assert np.isfinite(f[[n+"_return" for n in SHADOW]]).all().all()
    return f


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,k):1/cap for k in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        f=shadow(phase,signal,frame,schedule,experts)
        save(OUT/f"{phase}_shadow.parquet",lambda p:f.to_parquet(p))
        if phase=="test":
            assert sha(OUT/"validation_shadow.parquet")==json.loads((OUT/"training_receipt.json").read_text())["shadow"]
            f=pd.concat([pd.read_parquet(OUT/"validation_shadow.parquet"),f])
        assert f.index.is_unique and f.index.is_monotonic_increasing
        s=allocations(f,f.index.get_indexer(signal.index))
        for day,row in s.iterrows():
            for arm in arms[1:]:
                orders[arm][day]=basket(experts,day,row[arm])
        save(OUT/f"{phase}_allocation.csv",lambda p:s.to_csv(p))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)
    if phase=="validation":dump("training_receipt.json",dict(shadow=sha(OUT/"validation_shadow.parquet")))


def publish(attempt):
    src=PARENT/"source"
    paths=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    study.publish("delayed_expert_allocation",attempt,Path(__file__),ROOT/"docs/research_20261203_delayed_expert_allocation_protocol.md",
                  [src/n for n in ("run_expert_consensus.py","run_overseas_risk.py","run_breadth_payoffs.py","run_side_experts.py",
                                   "rank_risk_parent.py","run_cross_rank_expert.py")],paths,
                  {"preflight":["fit.json"],"validation":["selection.json","training_receipt.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="expert_consensus_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
