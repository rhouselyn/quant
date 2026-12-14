"""Train per-stock expected post-disclosure drift using only observed price responses."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import run_constituent_tail as tail
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
URL="https://datacenter-web.eastmoney.com/api/data/v1/get"
COLS=["SECURITY_CODE","REPORT_DATE","ACTUAL_PUBLISH_DATE"]
ARMS=("EVENT","TILT","MIX")
ANCHORS=(0,5,10,20,40)


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def decode(blob,syms,year):
    j=json.loads(blob)
    if j.get("code")==9201 and j.get("result") is None:
        return []
    assert j["success"] and j["code"]==0
    result=j["result"]; data=result["data"]
    assert len(data)==int(result["count"]) and int(result["pages"])<=1
    for row in data:
        assert row["SECURITY_CODE"] in syms and int(row["REPORT_DATE"][:4])==year
    return data


def download(task):
    y,group,syms=task
    start=f"{y}-12-31" if y==2008 else f"{y}-01-01"
    end=f"{y}-09-30" if y==2026 else f"{y}-12-31"
    codes=",".join('"'+n+'"' for n in syms)
    query=f"(REPORT_DATE>='{start}')(REPORT_DATE<='{end}')(SECURITY_CODE in ({codes}))"
    params=dict(reportName="RPT_PUBLIC_BS_APPOIN",columns=",".join(COLS),filter=query,
                sortColumns="SECURITY_CODE,REPORT_DATE",sortTypes="1,1",pageSize=500,pageNumber=1)
    file=OUT/"raw"/f"{y}_{group}.json"
    if not file.exists():
        for retry in range(4):
            try:
                r=requests.get(URL,params=params,timeout=30)
                r.raise_for_status();decode(r.content,syms,y)
                save(file,lambda p:p.write_bytes(r.content))
                break
            except (requests.RequestException,ValueError,KeyError):
                if retry==3:raise
                time.sleep(2**retry)
    rows=decode(file.read_bytes(),syms,y)
    return rows,dict(file=file.name,sha=sha(file),rows=len(rows),query=params)


def build():
    names=sorted(pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=["symbol"]).symbol.str.split(".").str[0].unique())
    assert len(names)==580
    (OUT/"raw").mkdir(exist_ok=True)
    tasks=[(y,i,names[i:i+100]) for y in range(2008,2027) for i in range(0,len(names),100)]
    rows=[];receipts=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for part,info in pool.map(download,tasks):
            rows.extend(part);receipts.append(info)
            if len(receipts)%12==0:print("disclosure packets",len(receipts),flush=True)
    f=pd.DataFrame(rows)[COLS].rename(columns=dict(zip(COLS,["code","period","published"])))
    f["period"]=pd.to_datetime(f.period);f["published"]=pd.to_datetime(f.published)
    assert not f.duplicated(["code","period"]).any()
    f=f.dropna(subset=["published"])
    assert (f.published>=f.period).all()
    check=f[(f.code=="000001")&(f.period==pd.Timestamp("2017-03-31"))].published
    assert check.tolist()==[pd.Timestamp("2017-04-22")] and len(f)>26000
    f=f.sort_values(["published","code","period"])
    save(OUT/"events.parquet",lambda p:f.to_parquet(p,index=False))
    dump("build.json",dict(raw=receipts,endpoint=URL,reports=len(f),sha=sha(OUT/"events.parquet"),original_report_checked=True))


def prices(start,end):
    q=pd.read_parquet(tail.DAILY,columns=["date","symbol","open","close","volume"],filters=[
        ("date",">=",pd.Timestamp(start)),("date","<=",pd.Timestamp(end))])
    v=q.pivot(index="date",columns="symbol",values="volume")
    v=v.loc[v.sum(1)>0]
    def panel(key):
        f=q.pivot(index="date",columns="symbol",values=key).reindex(index=v.index,columns=v.columns)
        return f.where(v.gt(0)&f.gt(0)).to_numpy()
    return v.index,v.columns,panel("open"),panel("close")


def reactions(events,tape):
    dates,names,opened,closed=tape
    events=events[(events.published>dates[0])&(events.published<dates[-1])].copy()
    ids=pd.Index(names.str.split(".").str[0]).get_indexer(events.code)
    assert (ids>=0).all()
    pre=dates.searchsorted(events.published,side="left")-1
    post=dates.searchsorted(events.published,side="right")
    events["post"]=post;events["sid"]=ids;events["symbol"]=names[ids].to_numpy()
    pairs,back=np.unique(np.column_stack([pre,post]),axis=0,return_inverse=True)
    p,t=pairs.T
    gap=np.log(opened[t]/closed[p]);session=np.log(closed[t]/opened[t])
    def excess(raw):
        count=np.isfinite(raw).sum(1)
        market=np.nansum(raw,axis=1)/np.maximum(count,1)
        return np.where(count[back]>=30,raw[back,ids]-market[back],np.nan)
    events["gap"]=excess(gap);events["session"]=excess(session)
    events["usable"]=dates[post].to_numpy()
    return events.dropna(subset=["gap","session"]).drop_duplicates(["symbol","post"],keep="last")


def design(reactions,ages,scale):
    z=np.clip((reactions-scale["median"])/scale["iqr"],-4,4)
    return np.column_stack([np.ones(len(z)),z,np.maximum(z,0)])*np.exp(-ages[:,None]/20)


def fit_state(f):
    lo,med,hi=np.percentile(f[["gap","session"]],[25,50,75],axis=0)
    scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
    x=design(f[["gap","session"]].to_numpy(),f.age.to_numpy(),scale)
    w=1/f.groupby(["symbol","post"]).target.transform("size").to_numpy()
    w/=w.sum()
    p=np.diag([0.,.01,.01,.01,.01])
    b=np.linalg.solve(x.T@(w[:,None]*x)+p,x.T@(w*f.target.to_numpy()))
    pred=x@b
    return dict(scale=scale,beta=b.tolist(),sd=max(1e-6,float(np.sqrt(w@(pred-w@pred)**2))))


def train():
    events=pd.read_parquet(OUT/"events.parquet")
    tape=prices("2008-01-01","2017-12-31")
    dates,names,opened,_=tape
    inputs=reactions(events,tape)
    ys=np.full_like(opened,np.nan)
    ys[:-6]=opened[6:]/opened[1:-5]-1
    counts=np.isfinite(ys).sum(1)
    market=np.nansum(ys,axis=1)/np.maximum(counts,1)
    sample=[]
    for age in ANCHORS:
        f=inputs.loc[inputs.post+age+6<len(dates)].copy()
        i=(f.post+age).to_numpy()
        f["age"]=age
        f["target"]=100*(ys[i,f.sid.to_numpy()]-market[i])
        sample.append(f.loc[(counts[i]>=30)&np.isfinite(f.target)])
    f=pd.concat(sample)
    assert len(f)>18000 and f.usable.max()<pd.Timestamp("2018")
    state=fit_state(f)
    dump("fit.json",dict(model=state,samples=len(f),events=f[["symbol","post"]].drop_duplicates().shape[0],
                         last_label=str(dates[(f.post+f.age+6).max()].date()),source=sha(OUT/"events.parquet")))


def preflight():
    dates=pd.bdate_range("2013-01-01",periods=120)
    names=pd.Index([f"{i:06d}.SZ" for i in range(35)])
    op=np.ones((120,35))*100;cl=op.copy()
    op[51,0]=103;cl[51,0]=105
    ev=pd.DataFrame(dict(code=["000000"],period=[dates[0]],published=[dates[50]]))
    f=reactions(ev,(dates,names,op,cl))
    assert f.usable.iat[0]==dates[51] and f.gap.iat[0]>0 and f.session.iat[0]>0
    cl[52:,0]=20
    pd.testing.assert_frame_equal(f,reactions(ev,(dates,names,op,cl)))
    scale=dict(median=[0.,0.],iqr=[1.,1.])
    x=design(np.ones((2,2)),np.array([0,20]),scale)
    np.testing.assert_allclose(x[0]/np.e,x[1])
    dump("ready.json",dict(strictly_after_publication=True,future_prefix=True,age_decay=True))


def evaluate(phase):
    signal=study.calendar(phase)
    if phase=="validation": sides={"L":ARMS,"S":ARMS}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text());assert sha(OUT/"validation_metrics.csv")==lock["metrics"]
        sides={s:[a.split("_")[1]] for s,a in lock["sides"].items()}
    arms=["BASE",*[a for s,ks in sides.items() for a in (s,*[s+"_"+k for k in ks])]]
    orders={a:{} for a in arms};trace=[]
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,key),[])[:cap]}
    if sides:
        state=json.loads((OUT/"fit.json").read_text());assert state["source"]==sha(OUT/"events.parquet")
        model=state["model"];tape=prices(signal.index[0]-pd.Timedelta(days=220),signal.index[-1])
        events=reactions(pd.read_parquet(OUT/"events.parquet"),tape).sort_values("post")
        shorts=pd.read_parquet(tail.PARENT/f"{phase}_events.parquet",filters=[("arm","=","S_CASH80")],
                               columns=["date","symbol","desired"])
        short_ref={d:g.set_index("symbol").desired.to_dict() for d,g in shorts.groupby("date")}
        for d,g in frame.groupby("date"):
            ix=tape[0].get_indexer([d],method="pad")[0]
            obs=events[(events.post<=ix)&(events.post>=ix-63)].drop_duplicates("symbol",keep="last").copy()
            obs["age"]=ix-obs.post
            obs["forecast"]=design(obs[["gap","session"]].to_numpy(),obs.age.to_numpy(),model["scale"])@model["beta"]
            assert (obs.usable<=d).all() and (obs.published<obs.usable).all()
            trace.append(obs.assign(date=d))
            v=obs.set_index("symbol").forecast
            amount=g.set_index("symbol").amount.where(lambda a:a>0)
            liquid=amount.rank(pct=True).gt(.6)&g.set_index("symbol").short_ok
            for s,kinds in sides.items():
                sign,cap,gross=(1,20,1.) if s=="L" else (-1,10,.8)
                ref={n:1/20 for n in experts[d,"long"]} if s=="L" else short_ref.get(d,{})
                eligible=amount.dropna().index if s=="L" else liquid[liquid].index
                scored=v.reindex(eligible).dropna().rename("score").reset_index()
                top=scored.sort_values(["score","symbol"],ascending=[sign<0,True]).head(cap).symbol
                event={n:gross/cap for n in top}
                tilted={n:w*(1+.5*np.tanh(sign*v.get(n,0)/model["sd"])) for n,w in ref.items()}
                if tilted:
                    factor=sum(ref.values())/sum(tilted.values())
                    tilted={n:w*factor for n,w in tilted.items()}
                mix={n:.5*(ref.get(n,0)+event.get(n,0)) for n in set(ref)|set(event)}
                plans={s:ref,**{s+"_"+k:{"EVENT":event,"TILT":tilted,"MIX":mix}[k] for k in kinds}}
                for a,ws in plans.items():orders[a][d]={(sign,n):w for n,w in ws.items()}
    save(OUT/f"{phase}_signals.parquet",lambda p:(pd.concat(trace) if trace else pd.DataFrame()).to_parquet(p,index=False))
    pairs=[];fields=["net","gross_ret","trading_cost","borrow_cost","turnover","long_w","short_w"]
    for a in arms:
        pw=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a in ("L","S"):
            ref=(pd.read_parquet(tail.LONG,filters=[("phase","=",phase),("arm","=","PAIR_REPLACE_full"),("book","=","L20")]).rename(columns={"trade_bps":"fee"})
                 if a=="L" else pd.read_parquet(tail.PARENT/f"{phase}_weeks.parquet",filters=[("arm","=","S_CASH80")]))
            v=pw[0].set_index(["date","fee"])[fields]
            np.testing.assert_allclose(v,ref.set_index(["date","fee"]).loc[v.index,fields],rtol=0,atol=1e-12)
        pairs.append(pw)
    study.finish(OUT,phase,arms,pairs,lambda t,a:False,lambda t,a:False)
    mp=OUT/f"{phase}_metrics.csv";t=pd.read_csv(mp,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    winners={};stats=[];w=pd.concat([p[0] for p in pairs])
    import rank_risk_parent as metrics
    for s,ks in sides.items():
        ok=[s+"_"+k for k in ks if tail.characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:winners[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee in (10,30):
            by=w[w.fee.eq(fee)].pivot(index="date",columns="arm",values="net")
            for k in ks:
                a=s+"_"+k;stats.append(dict(arm=a,fee=fee,**metrics.paired(by[a].to_numpy(),by[s].to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv";save(pp,lambda p:pd.DataFrame(stats).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=winners,metrics=sha(mp),pairs=sha(pp)))


def publish(attempt):
    src=ROOT/"outputs/constituent_tail_v1/a002/source"
    files=[tail.DAILY,tail.LONG,prior.M6,prior.TRAIN/"weekly.parquet",tail.PARENT/"pure_history.json"]
    for phase in ("validation","test"):
        files.extend([tail.PARENT/f"{phase}_events.parquet",tail.PARENT/f"{phase}_weeks.parquet",prior.PAIR/phase/"full_L20.parquet"])
    deps=[src/n for n in ("run_constituent_tail.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("announcement_drift",attempt,Path(__file__),ROOT/"docs/research_20261203_announcement_drift_protocol.md",
                  [*deps,ROOT/"docs/research_20261203_financial_release_dates.md"],files,{"preflight":["ready.json"],
                  "build":["events.parquet","build.json"],"train":["fit.json"],"validation":["selection.json","pure_lock.json"],
                  "history":["complete.json","pure_history.json"]},prerequisite="constituent_tail_a002_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
