"""Trade each strong seed within the turnover available to the reference on that side."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import run_side_experts as prior
import run_side_specialist_blends as blend
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/specialist_risk_budget_v1/a001"
KINDS=("HALF","BUDGET")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def distance(a,b):
    return sum(abs(a.get(n,0.)-b.get(n,0.)) for n in sorted(set(a)|set(b)))


def adjust(old,new,allowed,budget):
    if not old:return dict(new),1.,0.
    if not new:return {},1.,sum(old.values())
    kept={n:v for n,v in old.items() if n in allowed}
    forced=sum(old[n] for n in old if n not in kept)
    gap=distance(kept,new)
    step=.5 if budget is None else (min(1.,max(0.,budget-forced)/gap) if gap else 1.)
    result={n:(1-step)*kept.get(n,0.)+step*new.get(n,0.) for n in sorted(set(kept)|set(new))}
    return {n:v for n,v in result.items() if v>0},step,forced


def preflight():
    a,step,forced=adjust({"A":.4,"B":.6},{"C":1.},{"B","C"},.8)
    assert "A" not in a and np.isclose(forced,.4) and np.isclose(distance({"A":.4,"B":.6},a),.8)
    assert adjust({},{"A":1.},{"A"},0)[0]=={"A":1.}
    assert adjust({"A":1.},{},set(),0)[0]=={}
    dump("fit.json",dict(half=.5,forced_gate=True,reference_short=sha(PARENT/"pure_history.json")))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE"]
    if phase=="validation":
        for s in ("L","S"):arms.extend([s,s+"_SEED",s+"_HALF",s+"_BUDGET"])
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for s,k in lock["sides"].items():arms.extend([s,s+"_SEED",k])
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    need={s for s in ("L","S") if s in arms};alt=blend.alternatives(phase,frame,signal.index,need)
    orders={k:{} for k in arms};records=[]
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in p6.get((d,side),[])[:cap]}
    for s in sorted(need):
        side,sign,cap=("long",1,20) if s=="L" else ("short",-1,10)
        prev_seed={};prev_primary={};prev_budget={};union=set()
        for d in signal.index:
            a,b=experts[d,side],alt[d,s]
            primary={n:1/cap for n in a};seed={n:1/cap for n in b}
            reference=primary if s=="L" else {n:.8*v for n,v in blend.merge(a,b,union,cap,"STICKY").items()}
            union=set(a)|set(b)
            plans={s:reference,s+"_SEED":seed}
            allowed=set(p6.get((d,side),[]))|set(seed)
            budget=distance(primary,prev_primary)
            for k in KINDS:
                if s+"_"+k not in arms:continue
                allocation,step,forced=adjust(prev_seed if k=="HALF" else prev_budget,seed,allowed,None if k=="HALF" else budget)
                plans[s+"_"+k]=allocation
                if k=="BUDGET":prev_budget=allocation
                records.append(dict(date=d,arm=s+"_"+k,budget=budget,step=step,forced=forced,nominal=sum(allocation.values())))
            prev_primary,prev_seed=primary,seed
            for k,weights in plans.items():orders[k][d]={(sign,n):v for n,v in weights.items()}
    save(OUT/f"{phase}_adjustments.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[]
    for a in arms:
        pair=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a.endswith("_SEED"):blend.parent_check(phase,a[0],pair[0])
        if a=="S":
            ref=pd.read_parquet(PARENT/f"{phase}_weeks.parquet",filters=[("arm","=","S_CASH80")])
            for k in ("net","turnover","gross_ret","borrow_cost","trading_cost"):np.testing.assert_allclose(pair[0][k],ref[k],rtol=0,atol=1e-12)
        pairs.append(pair)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    f=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str});ann=f[f.period.eq("all")].set_index(["arm","fee"]).cagr
    w=pd.concat([p[0] for p in pairs]);selected={};details=[]
    import rank_risk_parent as metrics
    for s in sorted(need):
        ok=[s+"_"+k for k in KINDS if s+"_"+k in arms and characteristic.pure_gate(f,s+"_"+k,s)]
        if ok:selected[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee in (10,30):
            m=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for a in [k for k in m if k.startswith(s+"_")]:
                details.append(dict(arm=a,fee=fee,**metrics.paired(m[a].to_numpy(),m[s].to_numpy())))
    save(OUT/f"{phase}_pure_pairs.csv",lambda p:pd.DataFrame(details).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=selected,metrics=sha(OUT/f"{phase}_metrics.csv"),
         pairs=sha(OUT/f"{phase}_pure_pairs.csv")))


def publish(attempt):
    src=PARENT/"source"
    files=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([PARENT/"pure_history.json",PARENT/"complete.json",*(PARENT/(p+"_weeks.parquet") for p in ("validation","test"))])
    study.publish("specialist_turnover_budget",attempt,Path(__file__),ROOT/"docs/research_20261203_specialist_turnover_budget_protocol.md",
                  [src/n for n in ("run_side_specialist_blends.py","run_offshore_equity.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json","validation_pure_pairs.csv"],
                         "history":["complete.json","pure_history.json","test_pure_pairs.csv"]},prerequisite="specialist_risk_budget_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
