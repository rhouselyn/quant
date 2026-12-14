"""Freeze training-side exposures before a separate evaluation process."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from gross_long_dynamic import summarize
from gross_side_attribution import BASE, PARENT, ROOT, replay, verified

OUT = ROOT / "outputs/gross_train_lock_v1/a002"
SPEC = ROOT / "docs/research_20261212_gross_train_lock_protocol.md"
SPLITS = {"early": ("validation", "2021-01-08"), "locked": ("test", "2023-01-20")}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def event_rows(events):
    assert not events.duplicated(["date","side","symbol"]).any()
    return {date:{(v.side,v.symbol):(v.filled,v.asset_r if np.isfinite(v.asset_r) else 0.)
                  for v in g.itertuples() if v.filled>0} for date,g in events.groupby("date")}


def lock():
    engine=PARENT/"source/run_gross_window_control.py"
    assert digest(engine)==read(PARENT/"manifest.json")["files"][str(engine)]
    sys.path.insert(0,str(engine.parent))
    import run_gross_window_control as old
    receipt=read(PARENT/"complete.json")["files"]
    for name in ("fit.json","ready.json"):
        assert digest(PARENT/name)==receipt[name]
    fits,ready=read(PARENT/"fit.json"),read(PARENT/"ready.json")
    rows=[]
    result=dict(splits={},inputs={})
    inputs=[SPEC,PARENT/"fit.json",PARENT/"ready.json",engine,ROOT/"scripts/gross_train_lock.py"]
    for split,(phase,start) in SPLITS.items():
        cutoff=pd.Timestamp(start+" 18:00",tz="Asia/Shanghai")
        clock_path=PARENT/(phase+"_clock.parquet")
        clock=pd.read_parquet(clock_path,filters=[("date","<",pd.Timestamp(start))])
        clock=clock.loc[clock.known.lt(cutoff)].sort_index()
        dates=clock.index
        spec=ready[split]
        assert len(dates)==spec["train"] and str(dates[-1].date())==spec["last_train"]
        assert [(clock.side==s).sum() for s in (1,-1,0)]==spec["train_sides"]
        path=BASE/(phase+"_events.parquet")
        assert digest(path)==read(BASE/(phase+".json"))["files"][path.name]
        events=pd.read_parquet(path,filters=[("date","in",dates.tolist())])
        orders=event_rows(events)
        t=[pd.DatetimeIndex(clock[k]).asi8 for k in ("decision_at","entry_at","exit_at","known")]
        book=old.compile_book(dates,*t,clock.borrow_days.to_numpy(),clock.side.to_numpy(),[orders.get(d,{}) for d in dates])
        fit=fits[split]["WEEK_CURRENT"]
        beta=np.array(fit["beta"])[None,:]
        assert (beta[:,3:]==0).all()
        net,size,_,dd=old.simulate(book,beta,30)
        score=old.scores(net,dd,beta)[0].item()
        np.testing.assert_allclose(score,fit["score"],rtol=0,atol=1e-12)
        w=clock[["side","known"]].assign(split=split,multiplier=size[:,0],mass=book["mass"],gross=size[:,0]*book["mass"])
        rows.append(w)
        item=dict(first_test_decision=str(cutoff),train_start=str(dates[0].date()),train_end=str(dates[-1].date()),
                  latest_known=str(clock.known.max()),score=score)
        for key,side in (("long",1),("short",-1)):
            g=w.loc[w.side.eq(side)]
            scale=g.gross.sum()/g.mass.sum()
            np.testing.assert_allclose((g.mass*scale).mean(),g.gross.mean(),rtol=0,atol=1e-12)
            item[key]=dict(n=len(g),scale=scale,train_mean_gross=g.gross.mean())
        result["splits"][split]=item
        inputs.extend([path,clock_path])
    OUT.mkdir(parents=True,exist_ok=False)
    pd.concat(rows).to_csv(OUT/"train.csv")
    result["inputs"]={str(p.relative_to(ROOT)):digest(p) for p in [*inputs,OUT/"train.csv"]}
    (OUT/"lock.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(digest(OUT/"lock.json"))


def evaluate(expected_hash):
    assert digest(OUT/"lock.json")==expected_hash
    frozen=read(OUT/"lock.json")
    for p,h in frozen["inputs"].items():
        assert digest(ROOT/p)==h
    original=verified(PARENT,"complete.json","weeks.parquet").query("arm=='WEEK_CURRENT'")
    events=verified(BASE,"test.json","test_events.parquet")
    orders=event_rows(events)
    clock=verified(BASE,"test.json","test_weeks.parquet").query("fee==30").set_index("date")
    clock["decision_at"]=pd.read_parquet(PARENT/"test_clock.parquet",columns=["decision_at"]).decision_at
    clock["days"]=(clock.exit_at-clock.entry_at).dt.total_seconds()/86400
    results,intervals,weeks=[],[],[]
    max_error=0.
    for (split,fee),group in original.groupby(["split","fee"]):
        g=group.set_index("date").sort_index()
        dates=g.index
        s=frozen["splits"][split]
        cal=clock.loc[dates]
        assert dates.is_unique and set(g.side)=={-1,1}
        assert pd.Timestamp(s["first_test_decision"])==cal.decision_at.iloc[0]
        long=g.side.eq(1)
        sizes={"F":np.where(long,s["long"]["scale"],s["short"]["scale"]),
               "H":g.multiplier.where(long,s["short"]["scale"]), "D":g.multiplier}
        returns=pd.DataFrame(index=dates)
        labels=dict(split=split,fee=fee)
        exposures={}
        for book,size in sizes.items():
            net,turn,gross=replay(dates,orders,size,clock,fee)
            exposures[book]=gross
            if book=="D":
                err=np.abs(np.array([net,turn,gross]).T-g[["net","turnover","gross"]].to_numpy()).max()
                assert err<1e-12
                max_error=max(max_error,err)
            returns[book]=net
            weeks.append(pd.DataFrame(dict(**labels,book=book,date=dates,side=g.side,multiplier=size,gross=gross,net=net,turnover=turn)))
        np.testing.assert_array_equal(exposures["H"],np.where(long,exposures["D"],exposures["F"]))
        def span(c):
            return (c.exit_at.max()-c.entry_at.min()).total_seconds()/86400
        days=span(cal)
        results.extend(summarize(returns,days/365.2425,**labels,sample="full",group="all",k=0))
        for year,annual in returns.groupby(dates.year):
            results.extend(summarize(annual,span(cal.loc[annual.index])/365.2425,**labels,sample="year",group=str(year),k=0))
        n=len(dates)
        starts=np.random.default_rng(42).integers(0,n-7,(5000,(n+7)//8))
        ids=(starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
        for a,b in (("H","F"),("H","D"),("D","F")):
            delta=(returns[a]-returns[b])*10000
            lo,hi=np.quantile(delta.to_numpy()[ids].mean(1),[.025,.975])
            intervals.append(dict(**labels,pair=a+b,mean_bp=delta.mean(),lo=lo,hi=hi))
            ranked=delta.sort_values(ascending=False,kind="stable")
            for k in (1,3,5,10):
                removed=ranked.index[:k]
                years=(days-cal.loc[removed,"days"].sum())/365.2425
                results.extend(summarize(returns.drop(removed),years,**labels,sample="trim",group=a+b,k=k,
                                         removed_dates=" ".join(removed.strftime("%Y-%m-%d"))))
    paths=[OUT/"weeks.parquet",OUT/"metrics.csv",OUT/"paired.csv",OUT/"receipt.json"]
    assert not any(p.exists() for p in paths)
    pd.concat(weeks,ignore_index=True).to_parquet(paths[0],index=False)
    pd.DataFrame(results).to_csv(paths[1],index=False)
    pd.DataFrame(intervals).to_csv(paths[2],index=False)
    files=[*paths[:3],OUT/"lock.json",PARENT/"weeks.parquet",BASE/"test_events.parquet",BASE/"test_weeks.parquet",
           ROOT/"scripts/gross_long_dynamic.py",ROOT/"scripts/gross_side_attribution.py"]
    receipt=dict(max_error=max_error,files={str(p.relative_to(ROOT)):digest(p) for p in files})
    paths[3].write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    if sys.argv[1:]==["lock"]:
        lock()
    elif len(sys.argv)==3 and sys.argv[1]=="evaluate":
        evaluate(sys.argv[2])
    else:
        raise SystemExit("Use lock or evaluate <lock SHA-256>")
