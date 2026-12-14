"""Size each single-sided specialist basket using fixed cash or its own expected shortfall."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import run_side_experts as prior
import run_side_specialist_blends as specialist
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
PARENT=ROOT/"outputs/side_specialist_blends_v1/a003"
KINDS=("CASH80","ES")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def fraction(scenarios,primary,candidate,sign):
    if not primary or not candidate:return 1.,0.,0.,0
    def book(w):
        r=scenarios.reindex(columns=list(w)).to_numpy()
        weights=np.array(list(w.values()))
        return sign*np.nan_to_num(r)@weights,np.isfinite(r)@weights>=.8*weights.sum()-1e-12
    a,am=book(primary);b,bm=book(candidate);valid=am&bm;n=int(valid.sum())
    if n<63:return 1.,0.,0.,n
    count=int(np.ceil(n*.1))
    ea,eb=[float(max(0,-np.sort(v[valid])[:count].mean())) for v in (a,b)]
    return (min(1.,ea/eb) if eb>0 else 1.),ea,eb,n


def tape(raw):
    x=raw.assign(open=raw.open.where(raw.volume.gt(0)&raw.open.gt(0)))
    prices=x.pivot(index="date",columns="symbol",values="open").sort_index()
    return prices/prices.shift(5)-1


def preflight():
    d=pd.bdate_range("2016-01-01",periods=153)
    r=pd.DataFrame(dict(X=np.linspace(-.1,.1,len(d))),index=d);r["Y"]=2*r.X
    for sign in (1,-1):
        np.testing.assert_allclose(fraction(r,{"X":1.},{"Y":1.},sign)[0],.5)
    raw=pd.DataFrame(dict(date=d,symbol="X",open=100+np.sin(np.arange(len(d))),volume=5))
    limit=d[130];r2=raw.copy();r2.loc[r2.date>limit,"open"]=10
    pd.testing.assert_frame_equal(tape(raw).loc[:limit],tape(r2).loc[:limit])
    dump("fit.json",dict(window=126,tail=.10,cash_fraction=.8,known_ratio=True,prefix=True))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE"]
    if phase=="validation":
        for s in ("L","S"):arms.extend([s,s+"_SEED",s+"_FULL",s+"_CASH80",s+"_ES"])
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for s,k in lock["sides"].items():arms.extend([s,s+"_SEED",s+"_FULL",k])
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    need={s for s in ("L","S") if s in arms}
    other=specialist.alternatives(phase,frame,signal.index,need)
    if need:
        data=tape(pd.read_parquet(DAILY,columns=["date","symbol","open","volume"],filters=[
            ("date",">=",signal.index[0]-pd.Timedelta(days=270)),("date","<=",signal.index[-1])]))
    orders={a:{} for a in arms};previous={"L":set(),"S":set()};records=[]
    for day,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((day,side),[])[:cap]}
        for s in sorted(need):
            name,sign,cap=("long",1,20) if s=="L" else ("short",-1,10)
            a,b=experts[day,name],other[day,s]
            primary={n:1/cap for n in a}
            mixed=specialist.merge(a,b,previous[s],cap,"STICKY")
            previous[s]=set(a)|set(b)
            plans={s:primary,s+"_SEED":{n:1/cap for n in b},s+"_FULL":mixed}
            if s+"_CASH80" in arms:plans[s+"_CASH80"]={n:.8*w for n,w in mixed.items()}
            if s+"_ES" in arms:
                scenario=data.loc[:day].tail(126)
                w,ea,eb,n=fraction(scenario,primary,mixed,sign)
                plans[s+"_ES"]={k:w*v for k,v in mixed.items() if w}
                records.append(dict(date=day,side=s,weight=w,primary_es=ea,mixed_es=eb,n=n))
            for k,positions in plans.items():orders[k][day]={(sign,n):w for n,w in positions.items()}
    save(OUT/f"{phase}_risk.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[]
    for a in arms:
        result=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a.endswith("_SEED"):specialist.parent_check(phase,a[0],result[0])
        if a.endswith("_FULL") and phase=="validation":
            ref=pd.read_parquet(PARENT/"validation_weeks.parquet",filters=[("arm","=",a[0]+"_STICKY")])
            np.testing.assert_allclose(result[0][["net","turnover"]],ref[["net","turnover"]],rtol=0,atol=1e-12)
        pairs.append(result)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    t=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    winners={}
    for s in sorted(need):
        ok=[s+"_"+k for k in KINDS if s+"_"+k in arms and characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:winners[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
    paired=[]
    import rank_risk_parent as metrics
    w=pd.concat([v[0] for v in pairs])
    for s in sorted(need):
        for fee in (10,30):
            by=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for a in [k for k in by if k.startswith(s+"_")]:
                paired.append(dict(arm=a,fee=fee,control=s,**metrics.paired(by[a].to_numpy(),by[s].to_numpy())))
    save(OUT/f"{phase}_pure_pairs.csv",lambda p:pd.DataFrame(paired).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=winners,metrics=sha(OUT/f"{phase}_metrics.csv"),
         pairs=sha(OUT/f"{phase}_pure_pairs.csv")))


def publish(attempt):
    src=PARENT/"source"
    files=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    study.publish("specialist_risk_budget",attempt,Path(__file__),ROOT/"docs/research_20261203_specialist_risk_budget_protocol.md",
                  [src/n for n in ("run_side_specialist_blends.py","run_offshore_equity.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  [*files,DAILY,PARENT/"complete.json",PARENT/"validation_weeks.parquet"],
                  {"preflight":["fit.json"],"validation":["selection.json","pure_lock.json","validation_pure_pairs.csv"],
                   "history":["complete.json","pure_history.json","test_pure_pairs.csv"]},prerequisite="side_specialist_blends_a003_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
