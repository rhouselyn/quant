"""Forecast the realized payoff difference between two strong sleeves using available marks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ANCHOR=ROOT/"outputs/announcement_drift_v1/a001"
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
ARMS=("SETTLED","MARK","BOTH","SOFT")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def tape(start,end):
    f=pd.read_parquet(DAILY,columns=["date","symbol","open","close","volume"],filters=[
        ("date",">=",start),("date","<=",end)])
    f=f[f.volume.gt(0)]
    a=f.pivot(index="date",columns="symbol",values="open").sort_index()
    b=f.pivot(index="date",columns="symbol",values="close").reindex(index=a.index,columns=a.columns)
    return a.where(a.gt(0)),b.where(b.gt(0))


def mark(tape_,entry,day,filled,sign,charge):
    op,cl=tape_
    start=entry.tz_localize(None).normalize()
    window=cl.loc[start:day,filled.index]
    mass=filled.sum()
    carry=(day-start).days*.0835/365*mass if sign<0 else 0.
    if mass==0:
        return -charge,1.,None
    if window.empty or start not in op.index:
        return -charge-carry,0.,None
    open_=op.loc[start,filled.index]
    end=window.ffill().iloc[-1]
    ok=open_.notna()&end.notna()
    value=(sign*filled[ok]*(end[ok]/open_[ok]-1)).sum()-charge-carry
    latest=window.loc[:,ok].dropna(how="all").index.max() if ok.any() else None
    return value,filled[ok].sum()/mass,latest


def features(raw,kind):
    a=raw[...,:2] if kind=="SETTLED" else (raw[...,2:] if kind=="MARK" else raw)
    z=np.nan_to_num(np.clip(a/.05,-4,4))
    return np.concatenate((z,z.clip(min=0),np.isnan(a).astype(float)),axis=-1)


def fit(x,y,exits,decision,now):
    has_observation=(x[:,-(x.shape[1]//3):]==0).any(1)
    ix=np.flatnonzero((exits<now)&(decision<now.tz_localize(None).normalize())&has_observation)[-104:]
    if len(ix)<26:
        return None,None,ix
    a=x[ix]
    target=np.clip(y[ix],-.2,.2)
    w=.5**(np.arange(len(ix)-1,-1,-1)/52)
    w/=w.sum()
    center=w@a
    dev=a-center
    coef=np.linalg.solve((dev.T*w)@dev+.1*np.eye(a.shape[1]),dev.T@(w*(target-w@target)))
    return coef,float(w@target-center@coef),ix


def preflight():
    cal=pd.date_range("2017-01-02",periods=7,freq="D")
    op=pd.DataFrame({"a":[100.]*7,"b":[50.]*7},index=cal)
    cl=op.copy()
    cl.iloc[2]=[105.,46.]
    filled=pd.Series([.5,.2],index=op.columns)
    t=cal[0].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=9,minutes=30)
    a=mark((op,cl),t,cal[2],filled,1,.001)
    np.testing.assert_allclose(a[0],.5*.05-.2*.08-.001)
    cl.iloc[3:]=1000
    assert mark((op,cl),t,cal[2],filled,1,.001)==a
    rng=np.random.default_rng(4)
    x=features(rng.normal(0,.05,size=(45,4)),"BOTH");y=rng.normal(0,.05,45)
    ds=pd.date_range("2010",periods=45,freq="7D")
    end=ds.tz_localize("Asia/Shanghai")+pd.Timedelta(days=10)
    now=ds[32].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
    a,b,i=fit(x,y,end,ds,now)
    y[i[-1]+1:]=.19
    aa,bb,ii=fit(x,y,end,ds,now)
    assert b==bb and np.array_equal(a,aa) and np.array_equal(i,ii)
    dump("fit.json",dict(source=sha(ANCHOR/"complete.json"),future_quotes=True,feedback_delay=True,window=104,prior=.1))


def source(phases):
    reads={}
    for s in ("L","S"):
        weeks=pd.concat([pd.read_parquet(ANCHOR/f"{ph}_weeks.parquet",filters=[("arm","=",s),("fee","=",10)]) for ph in phases])
        weeks=weeks.sort_values("date").set_index("date")
        fills=pd.concat([pd.read_parquet(ANCHOR/f"{ph}_events.parquet",columns=["date","symbol","desired","filled"],
                                   filters=[("arm","=",s)]) for ph in phases])
        groups={d:g.sort_values("symbol").set_index("symbol") for d,g in fills.groupby("date")}
        reads[s]=weeks,groups
    idx=reads["L"][0].index
    assert idx.equals(reads["S"][0].index) and idx.is_unique
    y=(reads["L"][0].net-reads["S"][0].net).to_numpy()
    exits=pd.DatetimeIndex(reads["L"][0].exit_at)
    entries=pd.DatetimeIndex(reads["L"][0].entry_at)
    assert exits.is_monotonic_increasing and entries.is_monotonic_increasing
    op,cl=tape(idx[0]-pd.Timedelta(days=16),idx[-1])
    values=[];audit=[]
    for d in idx:
        now=d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
        ended=np.flatnonzero((exits<now)&(idx<d))
        held=np.flatnonzero((entries<=now)&(exits>now)&(idx<d))
        assert len(held)<=1
        row=[np.nan]*4
        for j,s in enumerate(("L","S")):
            w,stocks=reads[s]
            last=w.iloc[ended[-1]] if len(ended) else None
            if last is not None:
                row[j]=last.net
            observed=None;cover=0.;when=None
            if len(held):
                i=held[0]
                g=stocks.get(idx[i])
                filled=g.filled[g.filled>0] if g is not None else pd.Series(dtype=float)
                when=entries[i]
                row[j+2],cover,observed=mark((op,cl),when,d,filled,1 if s=="L" else -1,w.trading_cost.iloc[i])
                assert observed is None or observed<=d
            audit.append(dict(date=d,side=s,settled_exit=None if last is None else last.exit_at,held_entry=when,
                              last_quote=observed,coverage=cover,partial=row[j+2],completed=row[j]))
        values.append(row)
    return reads,idx,np.asarray(values),y,exits,pd.DataFrame(audit)


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS,"HALF"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal)
    plans={a:{} for a in arms}
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        reads,dates,raw,y,exits,audit=source(["validation"] if phase=="validation" else ["validation","test"])
        save(OUT/f"{phase}_marks.csv",lambda p:audit[audit.date.isin(signal.index)].to_csv(p,index=False))
        trace=[]
        for a in arms[1:]:
            x=features(raw,a)
            for d in signal.index:
                i=dates.get_loc(d)
                close=d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
                coef,bias,used=fit(x,y,exits,dates,close) if a!="HALF" else (None,None,[])
                pred=None if coef is None else float(x[i]@coef+bias)
                share=.5 if pred is None else ((1+np.tanh(pred/.05))/2 if a=="SOFT" else float(pred>=0))
                orders={}
                for s,q in (("L",share),("S",-(1-share))):
                    g=reads[s][1].get(d)
                    if g is not None:
                        for n,v in g.desired.items():
                            orders[n]=orders.get(n,0.)+q*v
                plans[a][d]={(1 if v>0 else -1,n):abs(v) for n,v in orders.items() if abs(v)>1e-12}
                trace.append(dict(date=d,arm=a,share=share,forecast=pred,training=len(used),latest_exit=exits[used[-1]] if len(used) else None,
                                  bias=bias,coefficients=json.dumps([] if coef is None else coef.tolist())))
        save(OUT/f"{phase}_signals.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src=ANCHOR/"source"
    deps=[src/n for n in ("run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[DAILY,ANCHOR/"complete.json",*(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events"))]
    study.publish("marked_sleeves",attempt,Path(__file__),ROOT/"docs/research_20261203_marked_sleeves_protocol.md",deps,files,
                  {"preflight":["fit.json"],"validation":["selection.json","validation_marks.csv","validation_signals.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
