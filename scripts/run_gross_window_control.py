"""Fit a one-sided gross exposure overlay and replay fixed benchmark orders."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "outputs/gross_window_control_v1/a001"
BASE = ROOT / "outputs/hybrid_benchmark_v1/a001"
PANEL = ROOT / "outputs/allocflow_transfer_small_v1/a004"
ARMS = ("WEEK_CURRENT", "PATH_CURRENT", "WEEK_MEMORY", "PATH_MEMORY")
HORIZONS = (13, 26, 52)
FEES = (10, 30)


def dump(name, obj):
    from run_cross_rank_expert import save
    save(OUT/name, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compile_book(dates, decisions, entries, exits, known, days, signs, rows):
    """Collapse fixed symbol-level orders while preserving overlap and drift exactly."""
    dates = pd.DatetimeIndex(dates)
    assert dates.is_unique and dates.is_monotonic_increasing
    assert np.all(decisions < entries) and np.all(entries < exits) and np.array_equal(exits[:-1], entries[1:])
    assert np.all(known >= exits) and np.all(np.diff(known) >= 0)
    end = np.searchsorted(known, decisions, side="right")
    assert np.all(end <= np.arange(len(dates)))
    gross, mass, carried, overlaps = [], [], [], []
    previous = {}
    for side, row in zip(signs, rows):
        held = {key: weight for key, (weight, ret) in row.items() if weight > 0}
        gross.append(sum(side * w * row[k][1] for k,w in held.items()))
        mass.append(sum(held.values()))
        carried.append(sum(previous.values()))
        shared = sorted(held.keys() & previous.keys())
        overlaps.append((np.array([held[k] for k in shared]),np.array([previous[k] for k in shared])))
        previous = {k:w*(1+row[k][1]) for k,w in held.items()}
    gross = np.array(gross)
    vol = [np.std(gross[max(0,j-8):j], ddof=1) if j>=2 else .03 for j in end]
    return dict(dates=dates, entries=entries, exits=exits, signs=np.array(signs), end=end, days=days,
                gross=gross, mass=np.array(mass), carried=np.array(carried), overlap=overlaps,
                risk=np.clip((np.array(vol)-.03)/.02,-3,3))


def training_books():
    from run_cross_rank_expert import sha
    assert sha(PANEL/"train_panel.npz")==read(PANEL/"train_panel.json")["sha256"]
    with np.load(PANEL/"train_panel.npz") as z:
        known=np.maximum(z["exit_ns"],z["label_available_ns"].max(axis=1))
        n=int((known < pd.Timestamp("2018-01-01",tz="Asia/Shanghai").value).sum())
        assert np.all(known[:n] < pd.Timestamp("2018-01-01",tz="Asia/Shanghai").value) and n>390
        symbols=z["symbols"]
        common=[z[k][:n] for k in ("dates","decision_ns","entry_ns","exit_ns")]
        side_rows={}
        for side,sign,cap in (("L",1,20),("S",-1,10)):
            rosters, fills, returns = (z[k+"_"+side][:n] for k in ("roster","fill","returns"))
            seq=[]
            for ids, fill, ret in zip(rosters,fills,returns):
                seq.append({(sign,str(symbols[k])):(float(fill[k])/cap, float(np.nan_to_num(ret[k],nan=0.)))
                            for k in ids if k>=0})
            side_rows[sign]=seq
        schedules=[np.ones(n,int),-np.ones(n,int),np.where((np.arange(n)//4)%2==0,1,-1)]
        return [compile_book(*common,known[:n],z["borrow_days"][:n],sign,
                             [side_rows[s][i] for i,s in enumerate(sign)]) for sign in schedules]


def actual_book(phase):
    import weekly_policy_study as study
    from run_cross_rank_expert import sha
    receipt=read(BASE/(phase+".json"))
    for k in ("weeks","events","orders"):
        name=f"{phase}_{k}.parquet"
        assert sha(BASE/name)==receipt["files"][name]
    signal=study.calendar(phase)
    dates=signal.index
    frame=pd.read_parquet(study.ORDERS/phase/study.TAG/"L20.parquet")
    cal=frame[["date","decision_at","entry_at","exit_at","borrow_days"]].drop_duplicates().set_index("date").loc[dates].copy()
    cal["label_available_at"]=frame.groupby("date").label_available_at.max().reindex(dates).fillna(cal.exit_at)
    assert len(cal)==len(dates)
    orders=pd.read_parquet(BASE/f"{phase}_orders.parquet")
    baskets={(d,s):g.symbol.tolist() for (d,s),g in orders.groupby(["date","side"])}
    signs=np.where(signal.isna(),0,np.where(signal>0,1,-1))
    intended=[{(s,str(sym)):1/(20 if s==1 else 10) for sym in baskets.get((d,s),[])} for d,s in zip(dates,signs)]
    events=pd.read_parquet(BASE/f"{phase}_events.parquet")
    rows={d:{(int(a.side),str(a.symbol)):(a.filled, a.asset_r if np.isfinite(a.asset_r) else 0.)
             for a in group.itertuples()} for d,group in events.groupby("date")}
    for d,targets in zip(dates,intended):
        assert set(rows.get(d,{}))==set(targets)
    times=[pd.DatetimeIndex(cal[k]).asi8 for k in ("decision_at","entry_at","exit_at","label_available_at")]
    book=compile_book(dates,*times,cal.borrow_days.to_numpy(),signs,[rows.get(d,{}) for d in dates])
    return book,frame,intended


def simulate(book,beta,fee,fixed=None):
    """Each column is its own independent cash, turnover, and performance history."""
    beta=np.atleast_2d(beta)
    n,k=len(book["dates"]),len(beta)
    net=np.zeros((n,k)); action=net.copy(); turn=net.copy(); dd=net.copy()
    nav=np.ones(k); peak=nav.copy()
    borrow=.0835 if fee==10 else .12
    for i,s in enumerate(book["signs"]):
        last=action[i-1] if i else np.full(k,.75)
        j=book["end"][i]
        mean=net[max(0,j-8):j].mean(axis=0) if j else np.zeros(k)
        underwater=dd[j-1] if j else np.zeros(k)
        z=(beta[:,0]+s*beta[:,1]+book["risk"][i]*beta[:,2]+(last-.75)*2*beta[:,3]
           +np.clip(mean/.02,-3,3)*beta[:,4]+np.clip(underwater/.10,0,3)*beta[:,5])
        g=.1+.9/(1+np.exp(-np.clip(z,-30,30))) if fixed is None else np.broadcast_to(fixed,(k,))
        g=g if s else np.zeros(k)
        # The last settlement is available at the execution open for sizing trades,
        # while the controller above sees only returns known at its earlier decision.
        drift=action[i-1]/(1+net[i-1]) if i else np.zeros(k)
        now,old=book["overlap"][i]
        common=np.minimum(g[:,None]*now,drift[:,None]*old).sum(axis=1)
        turn[i]=g*book["mass"][i]+drift*book["carried"][i]-2*common
        net[i]=g*book["gross"][i]-fee/10000*turn[i]-(s<0)*borrow/365*book["days"][i]*g*book["mass"][i]
        action[i]=g
        nav=nav*(1+net[i]);peak=np.maximum(peak,nav);dd[i]=1-nav/peak
    assert np.isfinite(net).all() and net.min()>-1 and turn.min()>-1e-10
    return net,action,turn,dd


def rolling(net,h,floor):
    window=np.lib.stride_tricks.sliding_window_view(net,h,axis=0)
    sd=window.std(axis=-1,ddof=1)
    return np.divide(np.sqrt(52)*window.mean(axis=-1),np.maximum(sd,floor),
                     out=np.zeros_like(sd),where=sd>1e-12)


def scores(net,dd,beta):
    weekly=52*(net-4*net**2).mean(axis=0)
    path=np.zeros(net.shape[1])
    for h in HORIZONS:
        sr=rolling(net,h,.002)
        path+=(sr.mean(0)+np.quantile(sr,.1,axis=0))/(2*len(HORIZONS))
    peak=dd.max(0)
    path+=52*np.log1p(net).mean(0)-3*peak-6*np.maximum(peak-.2,0)
    reg=.002*np.square(beta).sum(axis=1)
    return weekly-reg,path-reg


def library():
    rng=np.random.default_rng(42)
    b=rng.normal(0,.85,(256,6)); b[:,0]+=1.
    b[0]=[1,0,0,0,0,0]
    static=b.copy();static[:,3:]=0.
    return np.vstack([static,b])


def search(books,params,state,stop,checkpoint=None):
    for i in range(state["next"],stop,32):
        b=params[i:min(stop,i+32)]
        values=np.mean([scores(net,dd,b) for net,_,_,dd in (simulate(book,b,30) for book in books)],axis=0)
        for a in ARMS:
            if a.endswith("CURRENT") and i>=len(params)//2:continue
            v=values[int(a.startswith("PATH"))];idx=int(v.argmax())
            if a not in state["best"] or v[idx]>state["best"][a]["score"]:
                state["best"][a]=dict(index=i+idx,score=float(v[idx]),beta=b[idx].tolist())
        state["next"]=min(stop,i+32)
        if checkpoint:checkpoint(state)
    return state


def metrics(book,net,action,turn,dd):
    r=net[:,0]
    days=(book["exits"][-1]-book["entries"][0])/86400e9
    m=dict(cagr=float(np.expm1(np.log1p(r).sum()*365.2425/days)),bps=float(r.mean()*1e4),
           sharpe=float(np.sqrt(52)*r.mean()/r.std(ddof=1)),mdd=float(dd.max()),
           gross=float(np.mean(book["mass"]*action[:,0])),turn=float(turn.mean()))
    for h in HORIZONS:
        v=rolling(net,h,0.)
        m.update({f"q10_{h}":float(np.quantile(v,.1)),f"min_{h}":float(v.min())})
    return m


def preflight():
    books=training_books()
    p=library()[:64].copy()
    p[32:,3:]=.5
    one=search(books,p,{"next":0,"best":{}},64)
    tmp=search(books,p,{"next":0,"best":{}},32)
    restored=search(books,p,json.loads(json.dumps(tmp)),64)
    assert restored==one and set(one["best"])==set(ARMS)
    book,_,_=actual_book("validation")
    old=pd.read_parquet(BASE/"validation_weeks.parquet")
    for fee in FEES:
        net,_,turn,_=simulate(book,p[:1],fee,fixed=1.)
        ref=old[old.fee==fee].set_index("date").loc[book["dates"]]
        np.testing.assert_allclose(net[:,0],ref.net,rtol=0,atol=1e-12)
        np.testing.assert_allclose(turn[:,0],ref.turnover,rtol=0,atol=1e-12)
    # Shock the first still-unsettled outcome; today's feedback action must agree.
    import copy
    sample=books[0]; t=50;j=sample["end"][t]
    assert j<t
    other=copy.deepcopy(sample);other["gross"][j]+=.1
    a=simulate(sample,p[-1:],30)[1]; b=simulate(other,p[-1:],30)[1]
    np.testing.assert_array_equal(a[:t+1],b[:t+1])
    dump("ready.json",dict(resume=True,causal_shock=True,full_bridge=True,train_weeks=len(sample["dates"]),
                            train_last_exit=str(pd.Timestamp(sample["exits"][-1],tz="UTC"))))


def train():
    from run_cross_rank_expert import sha
    identity=sha(OUT/"manifest.json")
    statefile=OUT/"search_state.json"
    state=read(statefile) if statefile.exists() else dict(next=0,best={},manifest=identity)
    assert state["manifest"]==identity
    params=library()
    search(training_books(),params,state,len(params),lambda s:dump("search_state.json",s))
    dump("fit.json",state)


def evaluate(phase):
    from run_cross_rank_expert import save
    import rank_risk_parent as parent
    arms=list(ARMS) if phase=="validation" else [read(OUT/"validation.json")["selected"]]
    if arms==[None]:
        dump("history.json",dict(entered=False));return
    book,frame,intended=actual_book(phase)
    raw=read(OUT/"fit.json")["best"]
    rows=[];weekly=[];risk_gate={a:True for a in arms};audit=[]
    for fee in FEES:
        bench=None
        for a in ["FULL","HALF",*arms]:
            beta=np.array(raw[a]["beta"]) if a in arms else np.zeros(6)
            direct=simulate(book,beta,fee,fixed=dict(FULL=1.,HALF=.5).get(a))
            runs=[(a,direct)]
            if a in arms:
                mean=np.average(direct[1][:,0],weights=book["mass"])
                runs.append((a+"_MATCH",simulate(book,beta,fee,fixed=mean)))
            for name,values in runs:
                net,g,turn,dd=values
                m=metrics(book,*values); rows.append(dict(arm=name,fee=fee,**m))
                orders={d:{key:value*size for key,value in targets.items()} for d,targets,size in zip(book["dates"],intended,g[:,0])}
                checked,_=parent.replay(frame,book["dates"],(20,10,0.,0.),fee,.0835 if fee==10 else .12,
                                        target_picker=lambda group,*_: orders[group.date.iloc[0]])
                err=float(np.max(np.abs(checked.net.to_numpy()-net[:,0])))
                assert err<1e-12
                audit.append(err)
                weekly.append(pd.DataFrame(dict(date=book["dates"],side=book["signs"],arm=name,fee=fee,
                            multiplier=g[:,0],net=net[:,0],drawdown=dd[:,0],gross=g[:,0]*book["mass"],turnover=turn[:,0])))
                if name=="FULL": bench=(m,net[:,0])
                if name==a and name in arms:
                    base,baseline=bench
                    passed=all(m[k]>base[k] for k in ("sharpe","cagr","bps")) and m["mdd"]<base["mdd"] and m["mdd"]<=.2
                    if phase=="validation":
                        for segment in (book["dates"].year<2020,book["dates"].year==2020):
                            passed=passed and net[segment,0].mean()>baseline[segment].mean()
                    risk_gate[a]=bool(risk_gate[a] and passed)
                    current=m
                if name.endswith("_MATCH"):
                    assert abs(m["gross"]-current["gross"])<1e-12
                    risk_gate[a]=bool(risk_gate[a] and current["sharpe"]>m["sharpe"])
    ms=pd.DataFrame(rows)
    save(OUT/f"{phase}_metrics.csv",lambda path:ms.to_csv(path,index=False))
    save(OUT/f"{phase}_weeks.parquet",lambda path:pd.concat(weekly).to_parquet(path,index=False))
    eligible=ms[(ms.arm.isin([a for a in arms if risk_gate[a]])) & ms.fee.eq(30)].copy()
    selected=None
    if len(eligible):
        selected=eligible.loc[eligible[[f"q10_{h}" for h in HORIZONS]].mean(axis=1).idxmax(),"arm"]
    dump(("validation" if phase=="validation" else "history")+".json",dict(entered=True,selected=selected,gate=risk_gate,
         weeks=len(book["dates"]),books=len(rows),max_error=max(audit)))


def publish():
    import weekly_policy_study as study
    source=BASE/"source"
    inputs=[PANEL/"train_panel.npz",PANEL/"train_panel.json"]
    for phase in ("validation","test"):
        inputs.extend(BASE/f"{phase}_{name}.parquet" for name in ("events","weeks","orders"))
        inputs.append(BASE/f"{phase}.json")
    study.publish("gross_window_control","a001",Path(__file__),ROOT/"docs/research_20261211_gross_window_protocol.md",
                  [source/"rank_risk_parent.py",source/"run_cross_rank_expert.py"],inputs,
                  dict(preflight=["ready.json"],train=["fit.json","search_state.json"],
                       validation=["validation.json","validation_weeks.parquet","validation_metrics.csv"],history=["history.json"]),
                  prerequisite=["allocflow_transfer_a004_report","hybrid_benchmark_a001_test"])


if __name__=="__main__":
    if sys.argv[1]=="publish":
        sys.path.insert(0,str(ROOT/"outputs/research_worker_v1/host_a003"))
        sys.path.insert(0,str(BASE/"source"))
        publish()
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
