"""Project preregistered specialist tilts against the original book's market or variance risk."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_constituent_tail as tail
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ANN=ROOT/"outputs/announcement_drift_v1/a001"
VOTES=ROOT/"outputs/architecture_ballots_v1/a001"
KINDS=("RAW","BETA","VAR")
FIELDS=["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def market_tape(raw):
    v=raw.pivot(index="date",columns="symbol",values="volume");v=v[v.sum(1)>0]
    o=raw.pivot(index="date",columns="symbol",values="open").reindex(v.index)
    o=o.where(o.gt(0)&v.gt(0));r=o/o.shift()-1
    return r,r.mean(1).where(r.count(1)>=30)


def step_bound(b,delta):
    moving=np.abs(delta)>1e-14
    return min(1.,float(np.min(.5*b[moving]/np.abs(delta[moving])))) if moving.any() else 1.


def project(r,market,b,u):
    np.testing.assert_allclose(b.sum(),u.sum(),atol=1e-10,rtol=0)
    valid=np.isfinite(r);keep=np.isfinite(market)&((valid@b)>=.8*b.sum()-1e-12)
    r,valid,m=r[keep],valid[keep],market[keep]
    if len(r)<126:
        return {"BETA":b,"VAR":b},dict(observations=len(r),beta_step=0.,var_step=0.)
    beta=np.ones(len(b))
    for i in np.flatnonzero(valid.sum(0)>=126):
        ok=valid[:,i];z=m[ok]-m[ok].mean();den=z@z
        if den>1e-14:
            n=ok.sum();beta[i]=(n*(z@r[ok,i]/den)+63)/(n+63)
    filled=np.where(valid,r,m[:,None]);r0=filled@b
    delta=u-b
    centered=beta-np.average(beta,weights=b)
    den=b@(centered**2)
    clean=delta-(b*centered*(delta@beta)/den if den>1e-14 else 0.)
    scale=step_bound(b,clean)
    bw=b+scale*clean
    active=filled@delta
    dc=active-active.mean();var=dc@dc
    lam=float(np.clip(-2*((r0-r0.mean())@dc)/var,0,1)) if var>1e-18 else 1.
    vw=b+lam*delta
    assert abs(clean.sum())<1e-8 and abs((bw-b)@beta)<1e-8
    assert np.var(filled@vw)<=np.var(r0)+1e-12
    return dict(BETA=bw,VAR=vw),dict(observations=len(r),beta_step=scale,var_step=lam,
        base_beta=b@beta,raw_beta=u@beta,neutral_beta=bw@beta,var_beta=vw@beta,
        base_vol=r0.std(),raw_vol=(filled@u).std(),neutral_vol=(filled@bw).std(),var_vol=(filled@vw).std())


def preflight():
    rng=np.random.default_rng(42);m=rng.normal(0,.01,252);e=rng.normal(0,.006,(252,3))
    r=m[:,None]*np.array([.5,1.,2.])+e;b=np.array([.3,.3,.2])
    for u in (np.array([.23,.29,.28]),np.array([.37,.31,.12])):
        w,t=project(r,m,b,u)
        np.testing.assert_allclose(t["neutral_beta"],t["base_beta"],atol=1e-10)
        assert t["var_vol"]<=t["base_vol"]+1e-12
        np.testing.assert_allclose([w["VAR"].sum(),w["BETA"].sum()],[.8,.8])
    d=pd.bdate_range("2010-01-01",periods=160)
    raw=pd.DataFrame(dict(date=d,symbol="S",open=100+np.sin(np.arange(160)),volume=1))
    flip=raw.copy();flip.loc[flip.date>d[140],"open"]=105
    pd.testing.assert_frame_equal(market_tape(raw)[0].loc[:d[140]],market_tape(flip)[0].loc[:d[140]])
    assert json.loads((ANN/"pure_lock.json").read_text())["sides"]=={"L":"L_TILT","S":"S_TILT"}
    assert json.loads((VOTES/"pure_lock.json").read_text())["sides"]=={"L":"L_WEIGHT"}
    dump("fit.json",dict(sources=[sha(ANN/"complete.json"),sha(VOTES/"complete.json")],beta_shrink=63,days=252,minimum=126))


def load_orders(p,phase,arm):
    f=pd.read_parquet(p/f"{phase}_events.parquet",columns=["date","symbol","desired"],filters=[("arm","=",arm)])
    assert not f.duplicated(["date","symbol"]).any()
    return {d:g.set_index("symbol").desired.to_dict() for d,g in f.groupby("date")}


def evaluate(phase):
    signal=study.calendar(phase)
    if phase=="validation":sides={"L":KINDS,"S":KINDS}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text());assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        sides={s:list(dict.fromkeys(["RAW",a.split("_")[1]])) for s,a in lock["sides"].items()}
    arms=["BASE",*[a for s,ks in sides.items() for a in (s,*[s+"_"+k for k in ks])]]
    frame,cal,p6=study.phase_inputs(phase,signal)
    orders={a:{} for a in arms};stocks=[];measures=[]
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,key),[])[:cap]}
    if sides:
        r,m=market_tape(pd.read_parquet(tail.DAILY,columns=["date","symbol","open","volume"],filters=[
            ("date",">=",signal.index[0]-pd.Timedelta(days=430)),("date","<=",signal.index[-1])]))
    for side,ks in sides.items():
        ref=load_orders(ANN,phase,side);financial=load_orders(ANN,phase,side+"_TILT")
        other=load_orders(VOTES,phase,"L_WEIGHT") if side=="L" else financial
        sgn=1 if side=="L" else -1
        for d in signal.index:
            book=ref.get(d,{});a=financial.get(d,{});c=other.get(d,{})
            names=sorted(book);assert set(book)==set(a)==set(c)
            b=np.array([book[n] for n in names]);u=np.array([.5*(a[n]+c[n]) for n in names])
            weights={"BETA":b,"VAR":b}
            if len(b):
                observed=r.loc[:d,names].tail(252)
                weights,info=project(observed.to_numpy(),m.reindex(observed.index).to_numpy(),b,u)
                measures.append(dict(date=d,side=side,**info))
            plans={side:b,**{side+"_"+k:(u if k=="RAW" else weights[k]) for k in ks}}
            for arm,v in plans.items():
                assert np.all(v>=0) and np.isclose(v.sum(),b.sum(),atol=1e-9)
                orders[arm][d]={(sgn,n):w for n,w in zip(names,v)}
                stocks.extend(dict(date=d,arm=arm,symbol=n,reference=old,target=w) for n,old,w in zip(names,b,v))
    save(OUT/f"{phase}_risk.csv",lambda p:pd.DataFrame(measures).to_csv(p,index=False))
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(stocks).to_parquet(p,index=False))
    pairs=[]
    for a in arms:
        pair=study.ledger(OUT,phase,a,frame,cal,orders[a])
        if a in sides or a=="S_RAW":
            source=a if a in sides else "S_TILT"
            original=pd.read_parquet(ANN/f"{phase}_weeks.parquet",filters=[("arm","=",source)]).set_index(["date","fee"])
            v=pair[0].set_index(["date","fee"])[FIELDS];np.testing.assert_allclose(v,original.loc[v.index,FIELDS],atol=1e-12,rtol=0)
        pairs.append(pair)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv";t=pd.read_csv(path,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    w=pd.concat([p[0] for p in pairs]);hits={};stats=[]
    import rank_risk_parent as metrics
    for s,ks in sides.items():
        options=[s+"_"+k for k in ks]
        if phase=="test":options=[lock["sides"][s]]
        ok=[a for a in options if a!="S_RAW" and tail.characteristic.pure_gate(t,a,s)]
        if ok:hits[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee in (10,30):
            by=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for k in ks:
                a=s+"_"+k;stats.append(dict(arm=a,fee=fee,**metrics.paired(by[a].to_numpy(),by[s].to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv";save(pp,lambda p:pd.DataFrame(stats).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=hits,metrics=sha(path),pairs=sha(pp)))


def publish(attempt):
    src=VOTES/"source"
    deps=[src/n for n in ("run_constituent_tail.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    files=[tail.DAILY,*(p/f for p in (ANN,VOTES) for f in ("complete.json","pure_lock.json")),
           *(p/f"{ph}_events.parquet" for p in (ANN,VOTES) for ph in ("validation","test")),
           *(ANN/f"{ph}_weeks.parquet" for ph in ("validation","test"))]
    study.publish("active_risk_projection",attempt,Path(__file__),ROOT/"docs/research_20261203_active_risk_projection_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","pure_lock.json"],
                              "history":["complete.json","pure_history.json"]},prerequisite="architecture_ballots_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
