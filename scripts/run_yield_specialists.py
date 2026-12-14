"""Test actual cash distributions inside independently managed strong one-sided books."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import run_characteristic_books as characteristic
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
ANCHOR = ROOT/"outputs/announcement_drift_v1/a001"
UNIVERSE = characteristic.prior.STANDARD/"validation/universe.csv"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
COLS = ["SECURITY_CODE","REPORT_DATE","EX_DIVIDEND_DATE","EQUITY_RECORD_DATE","NOTICE_DATE","PRETAX_BONUS_RMB"]
FACTORS = ["payout","frequency"]
RULES = ("MARKET","INDUSTRY","EARN")
FIELDS = ["net","gross_ret","turnover","trading_cost","borrow_cost","short_w","long_w"]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def decode(blob,codes,year):
    j=json.loads(blob)
    if j.get("code")==9201 and j.get("result") is None:
        return []
    assert j["success"] and j["code"]==0
    result=j["result"]
    rows=result["data"]
    assert len(rows)==int(result["count"]) and int(result["pages"])<=1
    assert all(r["SECURITY_CODE"] in codes and int(r["EX_DIVIDEND_DATE"][:4])==year for r in rows)
    return rows


def download(task):
    year,group,codes=task
    path=OUT/"raw"/f"{year}_{group}.json"
    names=",".join('"'+v+'"' for v in codes)
    end=f"{year}-10-09" if year==2026 else f"{year}-12-31"
    filt=f"(EX_DIVIDEND_DATE>='{year}-01-01')(EX_DIVIDEND_DATE<='{end}')(SECURITY_CODE in ({names}))"
    params=dict(reportName="RPT_SHAREBONUS_DET",columns=",".join(COLS),filter=filt,
                pageSize=500,pageNumber=1,sortColumns="SECURITY_CODE,EX_DIVIDEND_DATE,REPORT_DATE",sortTypes="1,1,1")
    if not path.exists():
        for i in range(4):
            try:
                response=requests.get(URL,params=params,timeout=(10,30))
                response.raise_for_status()
                decode(response.content,codes,year)
                save(path,lambda p:p.write_bytes(response.content))
                break
            except (requests.RequestException,ValueError,KeyError):
                if i==3:
                    raise
                time.sleep(2**i)
    rows=decode(path.read_bytes(),codes,year)
    return rows,dict(file=path.name,sha=sha(path),query=filt,rows=len(rows))


def asof(days,ex,notice,values):
    age=(days[:,None]-ex[None,:]).astype("timedelta64[D]").astype(int)
    known=(ex[None,:]<days[:,None]) & (notice[None,:]<days[:,None])
    spans=[known & (age>365*k) & (age<=365*(k+1)) for k in range(3)]
    return np.column_stack([spans[0]@values,sum(s.any(axis=1).astype(int) for s in spans)])


def scores(frame,keys):
    g=frame.groupby(keys)[FACTORS]
    return 2*g.rank(method="average")/(g.transform("count")+1)-1


def adjust(base,score,classes):
    result=np.array(base,dtype=float)*score
    for k in np.unique(classes):
        mask=classes==k
        result[mask]*=base[mask].sum()/result[mask].sum()
    return result


def preflight():
    d=np.array(["2016-06-23","2016-06-24","2016-07-01","2017-06-24"],dtype="datetime64[D]")
    ex=d[:1]
    v=asof(d,ex,np.array(["2016-06-29"],dtype="datetime64[D]"),np.array([.04]))
    np.testing.assert_allclose(v,[[0,0],[0,0],[.04,1],[0,1]])
    b=np.array([.1,.2,.5])
    w=adjust(b,np.array([1.5,.8,.7]),np.array([1,1,2]))
    np.testing.assert_allclose([w[:2].sum(),w[2]],[.3,.5])
    f=pd.DataFrame(dict(date=[1,1],payout=[0,0],frequency=[1,1]))
    assert (scores(f,["date"])==0).all().all()
    dump("ready.json",dict(dual_dates=True,calendar_boundaries=True,tied_ranks=True,sector_budget=True))


def build():
    universe=pd.read_csv(UNIVERSE).set_index("symbol").industry_id
    codes=sorted(n.split(".")[0] for n in universe.index)
    assert len(codes)==len(set(codes))==580
    (OUT/"raw").mkdir(exist_ok=True)
    tasks=[(y,i,codes[i:i+100]) for y in range(2000,2027) for i in range(0,len(codes),100)]
    raw,receipts=[],[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r,meta in pool.map(download,tasks):
            raw.extend(r);receipts.append(meta)
            if len(receipts)%20==0:
                print("corporate action packets",len(receipts),flush=True)
    src=pd.DataFrame(raw,columns=COLS).rename(columns=dict(zip(COLS,["code","report","ex","record","notice","cash10"])))
    src=src.drop_duplicates()
    for col in ("report","ex","record","notice"):
        src[col]=pd.to_datetime(src[col])
    src["cash10"]=pd.to_numeric(src.cash10,errors="coerce")
    src=src[src.cash10.gt(0)&src.ex.notna()&src.notice.notna()].copy()
    assert not src.duplicated(["code","report","ex"]).any()
    price=pd.read_parquet(characteristic.RAW,columns=["date","symbol","volume","close"])
    price=price[price.volume.gt(0)&price.close.gt(0)].sort_values("date")
    groups={n:g for n,g in price.groupby("symbol")}
    events=[]
    for n in universe.index:
        quotes=groups[n]
        e=src[src.code.eq(n.split(".")[0])].copy()
        if e.empty:
            continue
        dates=pd.DatetimeIndex(quotes.date)
        ix=dates.searchsorted(e.ex)-1
        e=e.loc[ix>=0].copy();ix=ix[ix>=0]
        e["previous"]=dates[ix].to_numpy()
        e["cum_close"]=quotes.close.to_numpy()[ix]
        e["yield_at_ex"]=e.cash10/(10*e.cum_close)
        e["symbol"]=n
        assert (e.previous<e.ex).all()
        events.append(e[(e.ex-e.previous).dt.days<=31])
    events=pd.concat(events,ignore_index=True)
    check=events[events.code.eq("600000")&events.ex.eq("2016-06-23")]
    if "600000" in codes:
        assert len(check)==1 and np.isclose(check.cash10.iloc[0],5.15)
    assert len(events)>4000
    save(OUT/"events.parquet",lambda p:events.to_parquet(p,index=False))
    grouped={s:g for s,g in events.groupby("symbol")}
    info={}
    for phase,directory in (("train",characteristic.prior.TRAIN),("validation",characteristic.prior.STANDARD/"validation"),("test",characteristic.prior.STANDARD/"history")):
        f=pd.read_parquet(directory/"weekly.parquet",columns=["date","symbol","observed","amount"])
        f=f[f.observed & (f.date<pd.Timestamp("2018") if phase=="train" else f.date.isin(study.calendar(phase).index))].copy()
        parts=[]
        for s,g in f.groupby("symbol"):
            g=g.copy()
            days=g.date.to_numpy(dtype="datetime64[D]")
            es=grouped.get(s,events.iloc[:0])
            v=asof(days,es.ex.to_numpy(dtype="datetime64[D]"),es.notice.to_numpy(dtype="datetime64[D]"),es.yield_at_ex.to_numpy())
            usable=g.date.ge(groups[s].date.min()+pd.Timedelta(days=1095))
            g[FACTORS]=np.where(usable.to_numpy()[:,None],v,np.nan)
            g["seasoned"]=usable
            parts.append(g)
        panel=pd.concat(parts,ignore_index=True)
        panel["industry"]=panel.symbol.map(universe)
        panel["liquid"]=panel.amount.where(panel.amount.gt(0)).groupby(panel.date).rank(pct=True).gt(.6)
        for key,groups_ in (("market",["date"]),("sector",["date","industry"])):
            panel[[key+"_"+k for k in FACTORS]]=scores(panel,groups_).fillna(0).to_numpy()
        path=OUT/f"{phase}_features.parquet"
        save(path,lambda p:panel.drop(columns=["observed","amount"]).to_parquet(p,index=False))
        info[phase]=dict(rows=len(panel),seasoned=int(panel.seasoned.sum()),paid=int(panel.payout.gt(0).sum()),sha=sha(path))
    dump("build.json",dict(objects=receipts,rows=len(raw),used=len(events),events=sha(OUT/"events.parquet"),panel=info,url=URL))


def design(values):
    return np.column_stack([values,np.maximum(values,0)])


def train():
    path=OUT/"train_features.parquet"
    assert sha(path)==json.loads((OUT/"build.json").read_text())["panel"]["train"]["sha"]
    f=pd.read_parquet(path)
    l=pd.read_parquet(characteristic.prior.TRAIN/"labels.parquet")
    ok=l.valid & np.isfinite(l.ret) & (l.decision_at<l.entry_at) & (l.entry_at<l.exit_at) & (l.exit_at<=l.label_available_at) & (l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    l=l[ok & l.date.ge("2004")][["date","symbol","ret"]]
    f=f[f.seasoned].merge(l,on=["date","symbol"],validate="one_to_one")
    models={}
    cols=["sector_"+v for v in FACTORS]
    for side in ("L","S"):
        g=f if side=="L" else f[f.liquid]
        g=g[g.groupby(["date","industry"]).symbol.transform("count")>=2].copy()
        x=design(g[cols].to_numpy())
        y=np.expm1(g.ret).clip(-.2,.2).to_numpy()*(1 if side=="L" else -1)
        values=pd.DataFrame(np.column_stack([x,y]),index=g.index)
        centered=(values-values.groupby([g.date,g.industry]).transform("mean")).to_numpy()
        v,r=centered[:,:-1],centered[:,-1]
        w=1/g.groupby("date").symbol.transform("count").to_numpy()
        w/=w.sum()
        coef=np.linalg.solve((v.T*w)@v+.01*np.eye(v.shape[1]),v.T@(w*r))
        pred=x@coef
        sd=max(.0001,float(np.sqrt(w@(pred-w@pred)**2)))
        assert g.date.nunique()>450
        models[side]=dict(coef=coef.tolist(),sd=sd,weeks=g.date.nunique(),rows=len(g))
    dump("fit.json",dict(models=models,build=sha(OUT/"build.json"),last_label=str(l.date.max())))


def evaluate(phase):
    import rank_risk_parent as metrics
    signal=study.calendar(phase)
    frame,schedule,p6=study.phase_inputs(phase,signal)
    if phase=="validation":
        sides={s:RULES for s in ("L","S")}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        sides={s:[a.split("_")[1]] for s,a in lock["sides"].items()}
    plans={"BASE":{}}
    for d,z in signal.items():
        key,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in p6.get((d,key),[])[:cap]}
    universe=pd.read_csv(UNIVERSE).set_index("symbol").industry_id
    trace=[]
    if sides:
        file=OUT/f"{phase}_features.parquet"
        assert sha(file)==json.loads((OUT/"build.json").read_text())["panel"][phase]["sha"]
        panels={d:g.set_index("symbol") for d,g in pd.read_parquet(file).groupby("date")}
        models=json.loads((OUT/"fit.json").read_text())["models"]
    for s,rules in sides.items():
        events=pd.read_parquet(ANCHOR/f"{phase}_events.parquet",filters=[("arm","=",s)])
        by={d:g.sort_values("symbol").set_index("symbol").desired for d,g in events.groupby("date")}
        sign=1 if s=="L" else -1
        for a in [s,*[s+"_"+k for k in rules]]:
            plans[a]={}
        for d in signal.index:
            b=by.get(d,pd.Series(dtype=float))
            g=panels[d].reindex(b.index) if d in panels else pd.DataFrame(index=b.index)
            plans[s][d]={(sign,n):v for n,v in b.items()}
            for k in rules:
                if b.empty:
                    plans[s+"_"+k][d]={}
                    continue
                prefix="market" if k=="MARKET" else "sector"
                x=g[[prefix+"_"+v for v in FACTORS]].fillna(0).to_numpy()
                z=np.tanh(design(x)@models[s]["coef"]/models[s]["sd"]) if k=="EARN" else sign*x.mean(1)
                cls=np.zeros(len(b)) if k=="MARKET" else universe.loc[b.index].to_numpy()
                w=adjust(b.to_numpy(),1+.5*z,cls)
                np.testing.assert_allclose(w.sum(),b.sum(),rtol=0,atol=1e-12)
                plans[s+"_"+k][d]={(sign,n):v for n,v in zip(b.index,w)}
                trace.extend(dict(date=d,arm=s+"_"+k,symbol=n,base=old,target=v,score=score) for n,old,v,score in zip(b.index,b,w,z))
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(trace).to_parquet(p,index=False))
    pairs=[]
    for a in plans:
        pair=study.ledger(OUT,phase,a,frame,schedule,plans[a])
        if a in sides:
            ref=pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",filters=[("arm","=",a)]).set_index(["date","fee"])
            val=pair[0].set_index(["date","fee"])[FIELDS]
            np.testing.assert_allclose(val,ref.loc[val.index,FIELDS],rtol=0,atol=1e-12)
        pairs.append(pair)
    study.finish(OUT,phase,list(plans),pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(path,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    w=pd.concat([r[0] for r in pairs])
    wins,stats={},[]
    for s,rules in sides.items():
        ok=[s+"_"+k for k in rules if characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:
            wins[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee,g in w.groupby("fee"):
            vals=g.pivot(index="date",columns="arm",values="net")
            for k in rules:
                a=s+"_"+k
                stats.append(dict(arm=a,fee=fee,**metrics.paired(vals[a].to_numpy(),vals[s].to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv"
    save(pp,lambda p:pd.DataFrame(stats,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=wins,metrics=sha(path),pairs=sha(pp)))


def publish(attempt):
    src=ANCHOR/"source"
    deps=[src/n for n in ("run_characteristic_books.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    prior=characteristic.prior
    files=[UNIVERSE,characteristic.RAW,prior.TRAIN/"weekly.parquet",prior.TRAIN/"labels.parquet",ANCHOR/"complete.json",
           *(prior.STANDARD/ph/"weekly.parquet" for ph in ("validation","history")),
           *(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events"))]
    study.publish("yield_specialists",attempt,Path(__file__),ROOT/"docs/research_20261203_yield_specialists_protocol.md",deps,files,
                  {"preflight":["ready.json"],"build":["build.json","events.parquet",*[f"{ph}_features.parquet" for ph in ("train","validation","test")]],
                   "train":["fit.json"],"validation":["pure_lock.json","selection.json"],"history":["pure_history.json","complete.json"]},
                  prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
