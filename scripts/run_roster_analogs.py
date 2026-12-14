"""Price each currently proposed basket against its own settled historical observations."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
MODELS=("MEAN","NEIGH","RIDGE")
POLICIES=(*MODELS,"VOTE")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def panel(raw):
    def quotes(k):
        return raw.pivot(index="date",columns="symbol",values=k).sort_index()
    volume=quotes("volume")
    close=quotes("close").where(volume>0)
    opened=quotes("open").where(volume>0)
    log=np.log(close.where(close>0))
    r=log.diff()
    features=[log.diff(5), log.diff(20), r.pow(2).rolling(20).mean().pow(.5),
              r.gt(0).astype(float).where(r.notna()).rolling(20).mean()]
    idx=log.index
    # Sample previous episodes once per trade week. The most recent observation can be a partial week.
    end=pd.Series(np.arange(len(idx)),index=idx).groupby(idx.to_period("W-FRI")).last().to_numpy()
    x=np.stack([v.iloc[end].to_numpy() for v in features],axis=2)
    market=np.stack([v.mean(axis=1).iloc[end].to_numpy() for v in features],axis=1)
    realized=opened.shift(-6).div(opened.shift(-1).where(opened.shift(-1)>0)).sub(1).iloc[end].to_numpy()
    return idx,log.columns,end,x,market,realized


def estimators(x,y,query):
    mean=float(np.mean(y)) if len(y) else 0.
    if len(y)<26 or not np.isfinite(query).all():
        return dict.fromkeys(MODELS,mean), np.array([],dtype=int)
    lo,med,hi=np.percentile(x,[25,50,75],axis=0)
    scale=np.where(hi-lo>1e-8,hi-lo,1.)
    x=np.clip((x-med)/scale,-4,4)
    query=np.clip((query-med)/scale,-4,4)
    dist=np.sum(np.square(x-query),axis=1)
    selected=np.lexsort((-np.arange(len(y)),dist))[:26]
    center=x.mean(0)
    b=x-center
    coef=np.linalg.solve(b.T@b+52*np.eye(b.shape[1]),b.T@(y-mean))
    return dict(MEAN=mean,NEIGH=float(y[selected].mean()),RIDGE=float(mean+(query-center)@coef)),selected


def price(data,day,names,cap,sgn):
    dates,syms,end,x,market,realized=data
    # Decisions on an exchange holiday may refer to a previous week's final session.
    latest=dates.searchsorted(day,side="right")-1
    i=end.searchsorted(latest,side="right")-1
    assert i>=0 and dates[end[i]]<=day
    cols=syms.get_indexer(names)
    assert (cols>=0).all()
    if not len(cols):
        return dict.fromkeys(MODELS,0.),dict(n=0,latest="",neighbors="")
    old=np.arange(max(0,i-260),i)
    old=old[end[old]+6<latest]
    rows=np.r_[old,i]
    obs=x[rows[:,None],cols[None,:],:]
    complete=np.isfinite(obs).all(axis=2)
    state=np.nansum(np.where(complete[:,:,None],obs,np.nan),axis=1)/np.maximum(complete.sum(1),1)[:,None]
    state[complete.sum(1)<.8*len(cols)]=np.nan
    state=np.column_stack([state,market[rows]])
    returns=realized[old[:,None],cols[None,:]]
    ok=np.isfinite(state[:-1]).all(axis=1)&((np.isfinite(returns)&complete[:-1]).sum(1)>=.8*len(cols))
    old=old[ok]
    y=np.nansum(returns[ok],axis=1)*sgn/cap
    model,selected=estimators(state[:-1][ok],y,state[-1])
    latest_exit=dates[end[old[-1]]+6] if len(old) else None
    assert latest_exit is None or latest_exit<dates[latest]
    return model,dict(n=len(old),latest=str(latest_exit.date()) if latest_exit is not None else "",
                      neighbors=",".join(dates[end[old[selected]]].strftime("%Y-%m-%d")))


def preflight():
    rng=np.random.default_rng(42)
    d=pd.bdate_range("2016-01-01",periods=245)
    r=pd.DataFrame(dict(date=d,symbol="stock",open=100*np.exp(rng.normal(size=len(d))*.02),
                        close=100*np.exp(rng.normal(size=len(d))*.02),volume=100))
    day=d[d.weekday==4][-5]
    full=price(panel(r),day,["stock"],1,1)
    altered=r.copy()
    altered.loc[altered.date>day,["open","close"]]=500.
    assert full==price(panel(altered),day,["stock"],1,1)==price(panel(r[r.date<=day]),day,["stock"],1,1)
    y=np.ones(50)*.03
    model,sel=estimators(rng.normal(size=(50,8)),y,np.zeros(8))
    np.testing.assert_allclose(list(model.values()),.03)
    assert len(sel)==26 and full[1]["n"]>=26
    dump("fit.json",dict(k=26,history=260,ridge=52,prefix_invariance=True))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*POLICIES,"L","S","L_FILTER","S_FILTER"]
    if phase=="test":
        arms=study.phase_arms(OUT,phase,POLICIES)
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for side in lock["sides"]:
            arms.extend([side,side+"_FILTER"])
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={k:{} for k in arms}
    log=[]
    if len(arms)>1:
        raw=pd.read_parquet(DAILY,columns=["date","symbol","open","close","volume"],filters=[
            ("date",">=",signal.index[0]-pd.Timedelta(days=2120)),("date","<=",signal.index[-1])])
        data=panel(raw)
    borrow=frame.groupby("date").borrow_days.first()*.0835/365
    for day,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,s):1/cap for s in p6.get((day,side),[])[:cap]}
        if len(arms)==1:continue
        ls,ss=experts[day,"long"],experts[day,"short"]
        l,li=price(data,day,ls,20,1); s,si=price(data,day,ss,10,-1)
        lbook={(1,n):1/20 for n in ls};sbook={(-1,n):1/10 for n in ss}
        s={k:v-borrow[day]*len(ss)/10 for k,v in s.items()}
        for a in arms[1:]:
            if a in ("L","S"):
                orders[a][day]=lbook if a=="L" else sbook
                continue
            if a.endswith("_FILTER"):
                use_long=a[0]=="L"
                side_score=(l if use_long else s)["NEIGH"]
                orders[a][day]=(lbook if use_long else sbook) if side_score>0 else {}
                used=("NEIGH",)
            else:
                used=MODELS if a=="VOTE" else (a,)
                w=sum(l[k]>=s[k] for k in used)/len(used)
                orders[a][day]={**{k:w*v for k,v in lbook.items() if w},
                                **{k:(1-w)*v for k,v in sbook.items() if w<1}}
            for model in used:
                log.append(dict(date=day,arm=a,model=model,long=l[model],short=s[model],
                                **{"long_"+k:v for k,v in li.items()},**{"short_"+k:v for k,v in si.items()}))
    save(OUT/f"{phase}_estimates.parquet",lambda p:pd.DataFrame(log).to_parquet(p,index=False))
    pairs=[study.ledger(OUT,phase,k,frame,schedule,orders[k]) for k in arms]
    gate=characteristic.pure_gate
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in POLICIES and gate(t,a,"BASE"),lambda t,a:gate(t,a,"BASE"))
    metrics=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str})
    sides=[s for s in ("L","S") if s+"_FILTER" in arms and gate(metrics,s+"_FILTER",s)]
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=sides,metrics=sha(OUT/f"{phase}_metrics.csv")))


def publish(attempt):
    src=ROOT/"outputs/net_wealth_books_v1/a001/source"
    inputs=[DAILY,prior.M6,*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test"))]
    study.publish("roster_analogs",attempt,Path(__file__),ROOT/"docs/research_20261203_roster_analogs_protocol.md",
                  [src/n for n in ("run_characteristic_books.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],
                  inputs,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json"],
                          "history":["complete.json","pure_history.json"]},prerequisite="side_book_attribution_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
