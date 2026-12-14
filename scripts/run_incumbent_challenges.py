"""Require the long specialist's individual seeds to justify each replacement."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_architecture_ballots as ballots
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/architecture_ballots_v1/a001"
ARMS = ("MAJ","SUPER","JACK")
RANKS = ["rank_"+str(s) for s in range(42,47)]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def challenge(kind,previous,reference,ordered,ranks):
    pos={n:i for i,n in enumerate(ordered)}
    desired=set(reference)
    live=set(previous)&set(pos)
    forced=len(previous)-len(live)
    if len(live)>len(reference):
        live=set(sorted(live,key=pos.__getitem__)[:len(reference)])
    checks=[]
    for new in reference:
        if new in live:continue
        if len(live)<len(reference):
            live.add(new);continue
        for old in sorted(live-desired,key=pos.__getitem__,reverse=True):
            diff=ranks[old]-ranks[new]
            votes=int((diff>0).sum());minimum=int((diff.sum()-diff).min())
            passed={"ALL":True,"MAJ":votes>=3,"SUPER":votes>=4,"JACK":minimum>0}[kind]
            checks.append(dict(challenger=new,incumbent=old,votes=votes,minimum_ex_one=minimum,take=passed,
                               **dict(zip(RANKS,diff.tolist()))))
            if passed:
                live.remove(old);live.add(new);break
    assert len(live)==len(reference) and live.issubset(pos)
    return live,checks,forced


def preflight():
    r={"a":np.array([1,1,1,15,15]),"b":np.array([2,2,2,1,1]),"c":np.zeros(5,dtype=int)}
    for k,wants in (("MAJ",True),("SUPER",False),("JACK",False)):
        s,_,_=challenge(k,{"b"},["a"],["a","b"],r);assert ("a" in s)==wants
    for k in ARMS:
        assert challenge(k,{"b"},["c"],["c","b"],r)[0]=={"c"}
        assert challenge(k,{"missing"},["a"],["a","b"],r)[2]==1
    dump("fit.json",dict(reference="PAIR_REPLACE_full",rules=ARMS,seeds=RANKS))


def evaluate(phase):
    signal=study.calendar(phase)
    if phase=="validation":strategies=list(ARMS)
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text());assert sha(OUT/"validation_metrics.csv")==lock["metrics"]
        strategies=list(lock["sides"].values())
    arms=["BASE","L",*strategies];frame,schedule,original,experts=prior.baskets(phase,signal)
    plans={a:{} for a in arms};checks=[];changes=[]
    ranks=pd.read_parquet(prior.PAIR/phase/"ranks.parquet",filters=[("mode","=","full"),("side","=","long"),("long_n","=",0)])
    groups={d:g.sort_values(["mean_rank","symbol"]).set_index("symbol") for d,g in ranks.groupby("date")}
    previous={k:set() for k in ["ALL",*strategies]}
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,side),[])[:cap]}
        ref=experts[d,"long"];plans["L"][d]={(1,n):.05 for n in ref}
        g=groups.get(d,ranks.iloc[:0].set_index("symbol"))
        assert g.index.is_unique and set(ref).issubset(g.index)
        order=g.index.tolist();by=dict(zip(order,g[RANKS].to_numpy(dtype=int)))
        for k in previous:
            new,r,forced=challenge(k,previous[k],ref,order,by)
            if k=="ALL":assert new==set(ref)
            else:
                plans[k][d]={(1,n):.05 for n in sorted(new)}
                checks.extend(dict(date=d,arm=k,**m) for m in r)
                changes.append(dict(date=d,arm=k,forced=forced,retained=len(new&previous[k]),outside=len(new-set(ref))))
            previous[k]=new
    if strategies:
        save(OUT/f"{phase}_challenges.parquet",lambda p:pd.DataFrame(checks).to_parquet(p,index=False))
        save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(changes).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    ballots.check(pairs[1][0],ballots.reference("L",phase))
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv";t=pd.read_csv(path,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    ok=[k for k in strategies if ballots.tail.characteristic.pure_gate(t,k,"L")]
    winners={"L":max(ok,key=lambda k:(ann.loc[k]-ann.loc["L"]).min())} if ok else {}
    import rank_risk_parent as stats
    w=pd.concat([p[0] for p in pairs]);paired=[]
    for fee,g in w.groupby("fee"):
        net=g.pivot(index="date",columns="arm",values="net")
        for k in strategies:paired.append(dict(arm=k,fee=fee,**stats.paired(net[k].to_numpy(),net.L.to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv";save(pp,lambda p:pd.DataFrame(paired,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=winners,metrics=sha(path),pairs=sha(pp)))


def publish(attempt):
    src=PARENT/"source";deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[prior.M6,ballots.tail.LONG,*(prior.PAIR/ph/n for ph in ("validation","test") for n in ("ranks.parquet","full_L20.parquet"))]
    study.publish("incumbent_challenges",attempt,Path(__file__),ROOT/"docs/research_20261203_incumbent_challenges_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json","validation_decisions.csv"],
                  "history":["complete.json","pure_history.json"]},prerequisite="architecture_ballots_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
