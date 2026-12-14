"""Price this week's actual stock sleeves using only already-settled market and stock responses."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_index_futures_curve as futures
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/margin_flows_v1/a001"
ARMS=("MARKET","BOOK","QUARTERS")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def history(raw,credit):
    raw=raw[raw.date.isin(raw.groupby("date").volume.sum().loc[lambda s:s>0].index)]
    op=raw.pivot(index="date",columns="symbol",values="open")
    vol=raw.pivot(index="date",columns="symbol",values="volume")
    op=op.where(op.gt(0)&vol.gt(0))
    realized=(op.shift(-6)/op.shift(-1)-1).where(vol.gt(0))
    market=realized.mean(1).where(realized.count(1)>=30)
    x,source=futures.available(op.index,credit)
    return op.index,x,source,realized,market


def estimate(x, query, returns, market, minimum):
    x=x.to_numpy(float);y=market.to_numpy(float);r=returns.to_numpy(float)
    keep=np.isfinite(x).all(1)&np.isfinite(y)
    x,y,r=x[keep],y[keep],r[keep]
    assert len(y)>=minimum
    q25,med,q75=np.percentile(x,[25,50,75],axis=0)
    sd=np.maximum(q75-q25,1e-8)
    z=np.column_stack([np.ones(len(y)),np.clip((x-med)/sd,-4,4)])
    v=np.r_[1.,np.clip((query-med)/sd,-4,4)]
    def infer(z,target,intercept):
        n=len(z)
        penalty=np.diag(np.r_[intercept,np.full(z.shape[1]-1,n*.5)])
        return float(v@np.linalg.solve(z.T@z+penalty,z.T@target))
    m=infer(z,y,0)
    local=np.zeros(r.shape[1]);counts=np.isfinite(r).sum(0)
    for i in np.flatnonzero(counts>=minimum):
        ok=np.isfinite(r[:,i])
        local[i]=infer(z[ok],r[ok,i]-y[ok],126.)
    return m,local,counts


def price(tape, spot, names, arms):
    dates,x,sources,r,market=tape
    idx=dates.get_loc(spot)
    stop=idx-6
    start=stop-504
    assert start>=0 and dates[stop-1+6]<spot and sources.iat[idx]<spot
    query=x.iloc[idx].to_numpy(float)
    assert np.isfinite(query).all()
    rr=r.reindex(columns=names)
    def block(i,j,min_obs):
        return estimate(x.iloc[i:j],query,rr.iloc[i:j],market.iloc[i:j],min_obs)
    preds={}
    if "MARKET" in arms or "BOOK" in arms:
        m,local,n=block(start,stop,126)
        for a in ("MARKET","BOOK"):
            if a in arms:
                preds[a]=(np.full(len(names),m)+(local if a=="BOOK" else 0.),m,n)
    if "QUARTERS" in arms:
        fits=[block(i,i+126,63) for i in range(start,stop,126)]
        preds["QUARTERS"]=(np.median([m+loc for m,loc,_ in fits],axis=0),
                           float(np.median([m for m,_,_ in fits])),np.min([n for _,_,n in fits],axis=0))
    return preds,dates[stop-1+6],sources.iat[idx]


def preflight():
    rng=np.random.default_rng(42)
    dates=pd.bdate_range("2010-01-01",periods=560)
    keys=[f"S{i}" for i in range(34)]
    close=np.exp(rng.normal(0,.01,(560,34)).cumsum(0))*100
    df=pd.DataFrame(dict(date=np.repeat(dates,34),symbol=keys*560,open=close.ravel(),volume=1))
    macro=pd.DataFrame(rng.normal(size=(560,3)),index=dates)
    day=dates[530]
    initial=history(df,macro)
    changed=df.copy();changed.loc[changed.date>day,"open"]*=7
    altered=macro.copy();altered.loc[altered.index>=day]=300
    future=history(changed,altered)
    for t in (initial,future):
        assert t[4].iloc[-6:].isna().all()
    a,exit_day,src=price(initial,day,keys[:3],ARMS)
    b,_,_=price(future,day,keys[:3],ARMS)
    assert exit_day==dates[529] and src<day
    for k in ARMS:
        for u,v in zip(a[k],b[k]):np.testing.assert_array_equal(u,v)
    x=macro.iloc[:180];y=pd.Series(.032,index=x.index);r=pd.DataFrame({"A":y,"B":np.nan},index=x.index)
    m,delta,n=estimate(x,x.iloc[-1].to_numpy(),r,y,63)
    np.testing.assert_allclose([m,*delta],[.032,0,0],atol=1e-12)
    assert n.tolist()==[180,0]
    dump("fit.json",dict(window=504,segments=4,penalty=.5,residual_intercept=126,
                          prefix=True,last_exit_before_spot=True,minimum=[126,63],parent=sha(PARENT/"complete.json")))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms};trace=[];records=[]
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,key),[])[:cap]}
    if len(arms)>1:
        cols=json.loads((PARENT/"fit.json").read_text())["models"]["FINANCE"]["columns"]
        raw=pd.read_parquet(futures.DAILY,columns=["date","symbol","open","volume"],filters=[
            ("date",">=",signal.index.min()-pd.Timedelta(days=880)),("date","<=",signal.index.max())])
        data=history(raw,pd.read_parquet(PARENT/"factors.parquet",columns=cols))
        dates=data[0];cost=frame.groupby("date").borrow_days.first()*.0835/365
        for day in signal.index:
            ix=dates.get_indexer([day],method="pad")[0]
            assert ix>=0
            ls,ss=experts[day,"long"],experts[day,"short"]
            names=sorted(set(ls)|set(ss))
            values,settled,src=price(data,dates[ix],names,arms[1:])
            for a,(b,m,n) in values.items():
                v=dict(zip(names,b))
                l=sum(v[k] for k in ls)/20
                s=-sum(v[k]+cost[day] for k in ss)/10
                orders[a][day]={(1,k):1/20 for k in ls} if l>=s else {(-1,k):1/10 for k in ss}
                trace.append(dict(date=day,arm=a,source=src,settled=settled,spot=dates[ix],market=m,long=l,short=s))
                records.extend(dict(date=day,arm=a,symbol=k,stock=v[k],observations=int(c),in_long=k in ls,in_short=k in ss)
                               for k,c in zip(names,n))
    save(OUT/f"{phase}_predictions.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(records).to_parquet(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=PARENT/"source"
    files=[futures.DAILY,PARENT/"factors.parquet",PARENT/"fit.json",PARENT/"complete.json",prior.M6,
           *(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test"))]
    deps=[src/n for n in ("run_index_futures_curve.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("credit_recalibration",attempt,Path(__file__),ROOT/"docs/research_20261203_credit_recalibration_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite="margin_flows_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
