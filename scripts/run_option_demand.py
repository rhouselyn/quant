"""Estimate the payoff of the native long and short baskets from domestic option activity."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.special import expit

import run_session_majority as majority
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
SESSIONS = ROOT/"outputs/index_futures_curve_v1/a001/curve.parquet"
FIELDS = ["CALL_VOLUME","PUT_VOLUME","LEAVES_CALL_QTY","LEAVES_PUT_QTY"]
ARMS = {"VOLUME":[0,1],"POSITION":[2,3],"JOINT":[0,1,2,3],"JOINT_HUBER":[0,1,2,3]}
URL = "https://query.sse.com.cn/commonQuery.do"


def dump(name, value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def decode(raw,day):
    rows=[r for r in json.loads(raw)["result"] if str(r["SECURITY_CODE"])=="510050"]
    assert len(rows)==1,(day,len(rows))
    r=rows[0];assert pd.Timestamp(r["TRADE_DATE"])==day
    def count(k):
        return int(str(r[k]).replace(",",""))
    v=[count(k) for k in FIELDS]
    assert min(v)>=0 and sum(v[:2])==count("TOTAL_VOLUME") and sum(v[2:])==count("LEAVES_QTY")
    return v


def archive(day):
    path=OUT/"raw"/(day.strftime("%Y%m%d")+".json")
    if not path.exists():
        params=dict(isPagination="false",sqlId="COMMON_SSE_ZQPZ_YSP_QQ_SJTJ_MRTJ_CX",tradeDate=day.strftime("%Y%m%d"))
        for i in range(5):
            try:
                r=requests.get(URL,params=params,headers={"Referer":"https://www.sse.com.cn/","User-Agent":"Mozilla/5.0"},timeout=(8,20))
                r.raise_for_status();decode(r.content,day);save(path,lambda p:p.write_bytes(r.content));break
            except (requests.RequestException,ValueError,KeyError,AssertionError):
                if i==4:raise
                time.sleep(1+i)
    return [day,*decode(path.read_bytes(),day),sha(path)]


def build():
    sessions=pd.read_parquet(SESSIONS).index.sort_values()
    days=study.calendar("validation").index.union(study.calendar("test").index)
    required=sessions[(sessions>="2015-02-09") & (sessions<"2018")].union(sessions[sessions.searchsorted(days)-1]).sort_values()
    (OUT/"raw").mkdir(exist_ok=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,row in enumerate(pool.map(archive,required),1):
            rows.append(row)
            if n%100==0:print("official sessions",n,"/",len(required),flush=True)
    f=pd.DataFrame(rows,columns=["date",*FIELDS,"raw_sha"]).set_index("date")
    assert f.index.equals(required)
    save(OUT/"option_counts.parquet",lambda p:f.to_parquet(p))
    dump("build.json",dict(sessions=len(f),start=str(f.index.min().date()),end=str(f.index.max().date()),
                           counts=sha(OUT/"option_counts.parquet"),url=URL))


def factors(f):
    cv,pv,co,po=[f[k] for k in FIELDS]
    v=np.log((1+pv)/(1+cv));p=np.log((1+po)/(1+co))
    return pd.DataFrame(dict(volume_ratio=v,activity=np.log((1+cv+pv)/(1+co+po)),interest_ratio=p,relative=v-p),index=f.index)


def observe(f,day):
    i=f.index.searchsorted(day)-1
    if i<0 or day-f.index[i]>pd.Timedelta(days=14):
        return None,None
    assert f.index[i]<day
    return f.iloc[i].to_numpy(),f.index[i]


def design(raw,columns,scale):
    z=np.clip((raw-scale["center"])/scale["span"],-4,4)[:,columns]
    return np.column_stack([np.ones(len(z)),z,np.maximum(z,0)])


def fit(x,y,weight,huber):
    w=weight/weight.sum()
    if not huber:
        w=w*abs(y);w=w/w.sum()
    sign=np.where(y>=0,1.,-1.)
    def loss(coef):
        p=x@coef
        if huber:
            err=p-y
            head=np.where(abs(err)<=2,.5*err**2,2*abs(err)-2);grad=np.clip(err,-2,2)
        else:
            head=np.logaddexp(0,-sign*p);grad=-sign*expit(-sign*p)
        reg=coef.copy();reg[0]=0
        return w@head+.05*(reg@reg),x.T@(w*grad)+.1*reg
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"ftol":1e-13,"gtol":1e-8,"maxiter":500})
    assert res.success and np.max(np.abs(res.jac))<2e-5,res.message
    return res.x.tolist()


def preflight():
    dates=pd.date_range("2016-01-01",periods=10)
    f=pd.DataFrame(np.arange(40).reshape(10,4)+10,index=dates,columns=FIELDS)
    g=f.copy();g.loc[dates[4]:]=10000
    np.testing.assert_array_equal(observe(factors(f),dates[4])[0],observe(factors(g),dates[4])[0])
    assert observe(factors(f),dates[0])[0] is None
    x=np.ones((3,1));y=np.array([1.,1.,-4.])
    assert fit(x,y,np.ones(3),False)[0]<0
    dump("ready.json",dict(lag=True,wrong_side_cost=True))


def train():
    control=json.loads((OUT/"build.json").read_text());assert sha(OUT/"option_counts.parquet")==control["counts"]
    source=factors(pd.read_parquet(OUT/"option_counts.parquet"))
    f=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    f=f[f.date.between("2015-02-01","2017-12-31")].set_index(prior.KEY);f["amount"]=f.amount.where(f.observed);f["short_ok"]=True
    days,names,_,ids=majority.twins.roster(f)
    dates,r=majority.tape("2015-01-01","2017-12-31",names)
    raw=[];targets=[];groups=[];exits=[]
    for d,selected in zip(days,ids):
        parts=[v[v>=0] for v in np.split(selected,[40])]
        if len(parts[0])<32 or len(parts[1])<8:continue
        i=dates.searchsorted(d,side="right")-1
        for h in range(5):
            j=i+h
            if j+6>=len(dates):continue
            row,obs=observe(source,max(d,dates[j]))
            if row is None:continue
            assets=[np.prod(1+r[j+2:j+7,ix],axis=0)-1 for ix in parts]
            if any(np.isfinite(a).sum()<.8*len(a) for a in assets):continue
            gap=sum(np.nansum(a)/cap for a,cap in zip(assets,(40,10)))
            carry=.0835*(dates[j+6]-dates[j+1]).days/365*len(parts[1])/10
            raw.append(row);targets.append(100*(gap+carry));groups.append(d);exits.append(dates[j+6])
    a=np.asarray(raw);y=np.asarray(targets)
    q,m,t=np.percentile(a,[25,50,75],axis=0);scale=dict(center=m.tolist(),span=np.maximum(t-q,1e-8).tolist())
    assert len(a)>450 and max(exits)<pd.Timestamp("2018")
    g=pd.Series(groups);w=1/g.map(g.value_counts()).to_numpy()
    models={k:fit(design(a,c,scale),y,w,k.endswith("HUBER")) for k,c in ARMS.items()}
    dump("fit.json",dict(scale=scale,models=models,weeks=g.nunique(),anchors=len(a),last_exit=str(max(exits).date())))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal);plans={a:{} for a in arms};records=[]
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,side),[])[:cap]}
    if len(arms)>1:
        source=factors(pd.read_parquet(OUT/"option_counts.parquet"));state=json.loads((OUT/"fit.json").read_text())
        days,names,_,ids=majority.twins.roster(frame.set_index(prior.KEY)[["amount","short_ok"]])
        np.testing.assert_array_equal(days,signal.index)
        for d,selected in zip(days,ids):
            row,obs=observe(source,d)
            ls,ss=[names[v[v>=0]] for v in np.split(selected,[40])]
            for a in arms[1:]:
                contributions=(design(row[None,:],ARMS[a],state["scale"])[0]*state["models"][a] if row is not None else np.array([]))
                value=contributions.sum() if len(contributions) else np.nan
                w=(float(value>=0) if np.isfinite(value) else .5)
                if len(ss)==0:w=1.
                if len(ls)==0:w=0.
                plans[a][d]={**{(1,n):w/40 for n in ls if w>0},**{(-1,n):(1-w)/10 for n in ss if w<1}}
                records.append(dict(date=d,observed=obs,arm=a,long_share=w,value=value,contributions=json.dumps(contributions.tolist())))
    if records:save(OUT/f"{phase}_signals.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    parent=ROOT/"outputs/session_majority_v1/a001";src=parent/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[Path(p) for p in json.loads((parent/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    study.publish("option_demand",attempt,Path(__file__),ROOT/"docs/research_20261203_option_demand_protocol.md",
                  deps,[*files,SESSIONS],{"preflight":["ready.json"],"build":["build.json","option_counts.parquet"],
                  "train":["fit.json"],"validation":["selection.json","validation_signals.csv"],
                  "history":["complete.json","test_metrics.csv"]},prerequisite="session_majority_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),
          "history":lambda:evaluate("test")}[sys.argv[1]]()
