"""Apply explicit turnover penalties to the already trained daily backbone's positions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pure_sleeve_study as pure
import run_pure_daily_backbone as parent
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
BACKBONE = ROOT/"outputs/pure_daily_backbone_v1/a001"
MODEL = "CONV_LIST"
RULES = ("LIGHT", "NEAR", "STICK", "NEAR90", "STICK90", "DIRECT90")


def project(base, proposal, previous, penalty):
    if not len(base):
        return base.copy()
    b = base.to_numpy(dtype=float)
    t = proposal.reindex(base.index).to_numpy(dtype=float)
    p = previous.reindex(base.index).fillna(0.).to_numpy(dtype=float)

    def at(lam):
        d = t-lam*b-p
        prox = p+np.sign(d)*np.maximum(np.abs(d)-penalty*b,0)
        return np.clip(prox,.5*b,1.5*b)

    lo,hi = -4.,4.
    total = b.sum()
    for _ in range(54):
        mid = (lo+hi)*.5
        if at(mid).sum()>total:
            lo=mid
        else:
            hi=mid
    result = pd.Series(at((lo+hi)*.5),index=base.index)
    assert np.isclose(result.sum(),total,atol=2e-13,rtol=0)
    return result


def selected(phase):
    if phase=="validation":
        return {"L":["LIGHT","NEAR","STICK"],"S":["NEAR90","STICK90","DIRECT90"]}
    lock=pure.read(OUT/"selection.json")
    assert lock["fit"]==sha(OUT/"fit.json") and lock["metrics"]==sha(OUT/"validation_metrics.csv")
    return {side:[a] if a else [] for side,a in lock["selected"].items()}


def evaluate(phase):
    rules=selected(phase)
    short=pure.incumbent(phase,"S")
    days=pd.DatetimeIndex(short[0].date.unique()).sort_values()
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    parent.OUT=OUT
    long=parent.long_reference(phase,days,frame,schedule)
    books={"L":[long],"S":[short]}
    details=[]
    if any(rules.values()):
        parent.OUT=BACKBONE
        d=parent.get_panel()
        for side,ks in rules.items():
            if not ks:
                continue
            sign,cap = (1,20) if side=="L" else (-1,10)
            base={day:g.set_index("symbol").desired.sort_index() for day,g in books[side][0][1].groupby("date")}
            scores=parent.infer(d,days,side,[MODEL])
            target={}
            for day in days:
                b=base.get(day,pd.Series(dtype=float))
                s=scores[day][MODEL].sum(1)
                target[day]=parent.choose("TILT",b,s,[],cap)
            if phase=="validation":
                old=pd.read_parquet(BACKBONE/"validation_contributions.parquet",
                                    filters=[("side","=",side),("arm","=",MODEL+"_TILT")])
                expected=old.set_index(["date","symbol"]).weight.sort_index()
                got=pd.concat(target,names=["date","symbol"]).sort_index()
                assert expected.index.equals(got.index)
                np.testing.assert_allclose(expected,got,atol=1e-12,rtol=0)
            for k in ks:
                prev=pd.Series(dtype=float)
                orders={}
                for day in days:
                    factor = .9 if k.endswith("90") else 1.
                    b=base.get(day,pd.Series(dtype=float))*factor
                    proposal=target[day]*factor
                    if k=="LIGHT":
                        w=.5*(b+proposal)
                    elif k=="DIRECT90":
                        w=proposal
                    else:
                        coeff=.30 if k.startswith("NEAR") else .55
                        w=project(b,proposal,prev,coeff)
                    orders[day]={(sign,n):v for n,v in w.items()}
                    for n,v in w.items():
                        details.append((day,side,k,n,b[n],proposal[n],prev.get(n,0.),v))
                    prev=w
                books[side].append(study.ledger(OUT,phase,side+"_"+k,frame,schedule,orders))
    save(OUT/(phase+"_inventory.parquet"),lambda p:pd.DataFrame(details,columns=[
        "date","side","rule","symbol","reference","proposal","previous","target"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    b=pd.Series([.5,.5],index=["a","b"])
    t=pd.Series([.65,.35],index=b.index)
    prev=pd.Series([.5,.5],index=b.index)
    previous=pd.Series([.45,.55],index=b.index)
    np.testing.assert_allclose(project(b,t,prev,0),t,atol=1e-10,rtol=0)
    np.testing.assert_allclose(project(b,t,prev,.5),prev,atol=1e-10,rtol=0)
    assert np.abs(project(b,t,previous,.3)-previous).sum()<np.abs(t-previous).sum()
    all_cases=[]
    for c in (0.,.3,.55):
        ref=project(b,t,previous,c).to_numpy()
        z=np.linspace(.25,.75,5001)
        grid=np.stack([z,1-z],axis=1)
        candidates=np.vstack([grid,ref])
        obj=.5*(np.square(candidates-t.to_numpy())/b.to_numpy()).sum(1)+c*np.abs(candidates-previous.to_numpy()).sum(1)
        assert obj[-1]<=obj[:-1].min()+1e-11
        all_cases.append(c)
    b20=pd.Series(np.full(20,.05))
    t20=b20*(1+np.linspace(-.5,.5,20))
    capped=project(b20,t20,b20.shift(1).dropna(),.55)
    np.testing.assert_allclose(capped.sum(),1.,atol=2e-13,rtol=0)
    pure.dump(OUT/"fit.json",dict(parent=sha(BACKBONE/"fit.json"),architecture=MODEL,projection_preflight=all_cases))


def publish(attempt):
    src=BACKBONE/"source"
    deps=[src/n for n in ("pure_sleeve_study.py","run_pure_daily_backbone.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[*pure.inputs(),parent.PAIR43,*[parent.RANKS/h/"ranks.parquet" for h in ("validation","test")],
           *[BACKBONE/k for k in ("complete.json","fit.json","data.json","panel.npz","validation_contributions.parquet")],
           *[BACKBONE/f"{s}_{MODEL}_{i}.pt" for s in ("L","S") for i in parent.SEEDS]]
    stages={"preflight":["fit.json"],"validation":["selection.json","validation_inventory.parquet"],
            "history":["complete.json","test_metrics.csv"]}
    study.publish("pure_backbone_execution",attempt,Path(__file__),ROOT/"docs/research_20261204_pure_backbone_execution_protocol.md",
                  [*deps,ROOT/"docs/research_20261204_pure_backbone_execution_a002.md"],files,stages,prerequisite="pure_daily_backbone_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a=="publish":
        publish(sys.argv[2])
    elif a=="preflight":
        preflight()
    else:
        evaluate("test" if a=="history" else a)

