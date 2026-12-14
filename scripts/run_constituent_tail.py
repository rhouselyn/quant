"""Constrained empirical expected-shortfall and reward fits within each existing roster."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

import run_characteristic_books as characteristic
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/specialist_risk_budget_v1/a001"
LONG = ROOT/"outputs/rank_ensemble_v1/report/weekly.parquet"
DAILY = ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
KINDS = ("TAIL","GAIN")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def es(returns):
    losses = -np.sort(returns)
    mass = len(losses)/10
    full = int(mass)
    return float((losses[:full].sum() + (mass-full)*losses[full])/mass)


def solve(r, known, base, mode):
    keep = (known @ base) >= .8*base.sum()-1e-12
    r, known = r[keep], known[keep]
    n, k = r.shape
    if n<126:
        return base.copy(),n
    frozen = known.sum(0)<126
    bounds = [(b,b) if lock else (.5*b,1.5*b) for b,lock in zip(base,frozen)]
    bounds += [(None,None)]+[(0,None)]*n
    inequalities = hstack([csr_matrix(-r),csr_matrix(-np.ones((n,1))),-eye(n)],format="csr")
    rhs=np.zeros(n)
    e=np.r_[np.zeros(k),1.,np.full(n,10./n)]
    if mode=="GAIN":
        inequalities=vstack([inequalities,csr_matrix(e[None,:])],format="csr")
        rhs=np.r_[rhs,es(r@base)+1e-10]
        objective=np.r_[-r.mean(0),0.,np.zeros(n)]
    else:
        objective=e
    solution=linprog(objective,A_ub=inequalities,b_ub=rhs,A_eq=np.r_[np.ones(k),np.zeros(n+1)][None,:],
                     b_eq=[base.sum()],bounds=bounds,method="highs")
    if not solution.success:
        raise RuntimeError(solution.message)
    w=solution.x[:k]
    np.testing.assert_allclose(w.sum(),base.sum(),atol=5e-8,rtol=0)
    assert (w>=.5*base-5e-8).all() and (w<=1.5*base+5e-8).all()
    assert es(r@w)<=es(r@base)+2e-7
    if mode=="GAIN":
        assert (r@(w-base)).mean()>=-2e-7
    return w,n


def tape(raw):
    px=raw.assign(open=raw.open.where(raw.volume.gt(0)&raw.open.gt(0))).pivot(index="date",columns="symbol",values="open").sort_index()
    return px/px.shift(5)-1


def preflight():
    r=np.column_stack([np.full(150,.01),np.full(150,-.03)])
    b=np.array([.4,.4])
    assert np.isclose(es(np.array([-5.,-3.,*[0.]*13])),(5+1.5)/1.5)
    for k in KINDS:
        ans,_=solve(r,np.ones(r.shape,bool),b,k)
        np.testing.assert_allclose(ans,[.6,.2])
        ans,_=solve(r[:50],np.ones((50,2),bool),b,k)
        np.testing.assert_array_equal(ans,b)
    dates=pd.bdate_range("2010-01-01",periods=160)
    raw=pd.DataFrame(dict(date=dates,symbol="A",open=np.arange(160)+100.,volume=10))
    changed=raw.copy()
    changed.loc[changed.date>dates[133],"open"]=1.
    pd.testing.assert_frame_equal(tape(raw).loc[:dates[133]],tape(changed).loc[:dates[133]])
    dump("fit.json",dict(scenarios=252,minimum=126,tail_fraction=.1,cap=[.5,1.5],source=sha(PARENT/"pure_history.json")))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE"]
    if phase=="validation":
        sides={"L":KINDS,"S":KINDS}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert sha(OUT/"validation_metrics.csv")==lock["metrics"]
        sides={side:[arm.split("_")[1]] for side,arm in lock["sides"].items()}
    for side,kinds in sides.items():
        arms.extend([side,*[side+"_"+k for k in kinds]])
    orders={a:{} for a in arms}
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,key),[])[:cap]}
    records=[]
    if sides:
        data=tape(pd.read_parquet(DAILY,columns=["date","symbol","open","volume"],filters=[
            ("date",">=",signal.index.min()-pd.Timedelta(days=430)),("date","<=",signal.index.max())]))
        ref=pd.read_parquet(PARENT/f"{phase}_events.parquet",columns=["date","symbol","desired"],filters=[("arm","=","S_CASH80")])
        by_day={d:g.set_index("symbol").desired.to_dict() for d,g in ref.groupby("date")}
    for side,kinds in sides.items():
        sign=1 if side=="L" else -1
        for d in signal.index:
            original={n:1/20 for n in experts[d,"long"]} if side=="L" else by_day.get(d,{})
            orders[side][d]={(sign,n):w for n,w in original.items()}
            names=sorted(original)
            b=np.array([original[n] for n in names])
            for k in kinds:
                arm=side+"_"+k
                orders[arm][d]={}
                if not names:
                    continue
                raw=data.loc[:d].tail(252).reindex(columns=names).to_numpy()
                known=np.isfinite(raw)
                r=sign*np.where(known,raw,0.)
                w,n=solve(r,known,b,k)
                selected=r[(known@b)>=.8*b.sum()-1e-12]
                for name,old,new in zip(names,b,w):
                    orders[arm][d][sign,name]=new
                    records.append(dict(date=d,arm=arm,symbol=name,reference=old,target=new,n=n,
                        base_es=es(selected@b) if n else None,target_es=es(selected@w) if n else None,
                        base_mean=(selected@b).mean() if n else None,target_mean=(selected@w).mean() if n else None))
    columns=["date","arm","symbol","reference","target","n","base_es","target_es","base_mean","target_mean"]
    targets=OUT/f"{phase}_targets.parquet"
    save(targets,lambda p:pd.DataFrame(records,columns=columns).to_parquet(p,index=False))
    assert bool(records)==bool(sides)
    dump(f"{phase}_target_receipt.json",dict(sides=sorted(sides),rows=len(records),sha=sha(targets)))
    pairs=[]
    fields=["net","gross_ret","turnover","trading_cost","borrow_cost","short_w","long_w"]
    for a in arms:
        replay=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a in ("S","L"):
            if a=="S":
                baseline=pd.read_parquet(PARENT/f"{phase}_weeks.parquet",filters=[("arm","=","S_CASH80")])
            else:
                baseline=pd.read_parquet(LONG,filters=[("phase","=",phase),("arm","=","PAIR_REPLACE_full"),("book","=","L20")]).rename(columns={"trade_bps":"fee"})
            ix=["date","fee"]
            t=replay[0].set_index(ix)[fields]
            np.testing.assert_allclose(t,baseline.set_index(ix).loc[t.index,fields],atol=1e-12,rtol=0)
        pairs.append(replay)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    metrics_path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(metrics_path,dtype={"period":str})
    if phase=="validation":
        previous=ROOT/"outputs/constituent_tail_v1/a001/validation_metrics.csv"
        assert sha(previous)==sha(metrics_path)
    cagr=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    winners={}
    paired=[]
    import rank_risk_parent as metrics
    w=pd.concat([p[0] for p in pairs])
    for side,kinds in sides.items():
        candidates=[side+"_"+k for k in kinds]
        eligible=[a for a in candidates if characteristic.pure_gate(t,a,side)]
        if eligible:
            winners[side]=max(eligible,key=lambda a:(cagr.loc[a]-cagr.loc[side]).min())
        for fee in (10,30):
            by=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for a in candidates:
                paired.append(dict(arm=a,fee=fee,control=side,**metrics.paired(by[a].to_numpy(),by[side].to_numpy())))
    p=OUT/f"{phase}_pure_pairs.csv"
    save(p,lambda path:pd.DataFrame(paired).to_csv(path,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=winners,metrics=sha(metrics_path),pairs=sha(p)))


def publish(attempt):
    src=PARENT/"source"
    files=[DAILY,LONG,prior.M6,PARENT/"pure_history.json",ROOT/"outputs/constituent_tail_v1/a001/validation_metrics.csv"]
    for phase in ("validation","test"):
        files.extend([PARENT/f"{phase}_events.parquet",PARENT/f"{phase}_weeks.parquet",prior.PAIR/phase/"full_L20.parquet"])
    study.publish("constituent_tail",attempt,Path(__file__),ROOT/"docs/research_20261203_constituent_tail_protocol.md",
                  [ROOT/"docs/research_20261203_constituent_tail_recovery_a002.md",*[src/n for n in ("run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]],
                  files,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json","validation_targets.parquet"],
                         "history":["complete.json","pure_history.json","test_target_receipt.json"]},prerequisite="specialist_risk_budget_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
