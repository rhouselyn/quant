"""Separate the stock-level components of the prior full-strategy winner from its direction."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_characteristic_books as characteristic
import run_cost_basis as cost
import run_residual_path as residual
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
RESID=ROOT/"outputs/residual_path_v1/a001"
COST=ROOT/"outputs/cost_basis_v1/a001"
ANCHOR=ROOT/"outputs/announcement_drift_v1/a001"
RULES=("PAIR","COST","FUSED")
FIELDS=["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def tilted(base,sign,rank):
    w=base*(1+.5*sign*rank)
    return w/w.sum()*base.sum() if len(base) else base


def preflight():
    sig=pd.Series([-.8,.2,.7],index=list("abc"))
    b=np.full(3,.05)
    for s in (1,-1):
        np.testing.assert_allclose(tilted(b,s,sig.to_numpy()),residual.tilted(list(sig.index),20,s,sig))
        mix=(tilted(b,s,sig.to_numpy())+tilted(b,s,-sig.to_numpy()))/2
        np.testing.assert_allclose(mix.sum(),b.sum())
    assert json.loads((RESID/"selection.json").read_text())["selected"]=="FUSION"
    dump("fit.json",dict(pair=sha(RESID/"fit.json"),tree=sha(COST/"fit.json"),coefficient=.5))


def scores(phase,dates):
    directory=characteristic.prior.STANDARD/("validation" if phase=="validation" else "history")
    f,_=residual.panel(directory,dates)
    x=torch.from_numpy(f.to_numpy())
    params=json.loads((RESID/"fit.json").read_text())
    parts=[]
    for seed,m in zip(residual.SEEDS,params["members"]):
        path=RESID/f"net_{seed}.pt"
        assert sha(path)==m["digest"] and list(f)==m["features"]
        net=residual.model().eval()
        net.load_state_dict(torch.load(path,weights_only=True)["net"])
        with torch.no_grad():
            parts.append(torch.cat([net(block).flatten() for block in x.split(4096)]).numpy())
    pair=pd.Series(np.mean(parts,axis=0),index=f.index)
    f=cost.features(dates)
    cp=json.loads((COST/"fit.json").read_text())
    assert cp["tree_sha"]==sha(COST/"tree.pkl") and cp["features"]==list(f)
    tree=pickle.loads((COST/"tree.pkl").read_bytes())
    value=pd.Series(tree.predict(f.to_numpy()),index=f.index)
    ranks=pd.concat([2*col.groupby(level="date").rank(pct=True)-1 for col in (pair,value)],axis=1)
    ranks.columns=["PAIR","COST"]
    return {d:g.droplevel(0) for d,g in ranks.groupby(level=0)}


def values(ns,b,sign,g):
    x=g.reindex(ns).fillna(0)
    p=tilted(b,sign,x.PAIR.to_numpy())
    c=tilted(b,sign,x.COST.to_numpy())
    return dict(PAIR=p,COST=c,FUSED=.5*(p+c))


def bridge(phase,signal,books,scored):
    raw=pd.read_parquet(RESID/f"{phase}_events.parquet",filters=[("arm","=","FUSION")])
    by={d:g.set_index("symbol").desired for d,g in raw.groupby("date")}
    err=0.
    for d,z in signal.items():
        if pd.isna(z):
            assert d not in by
            continue
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        ns=books.get((d,side),[])[:cap]
        if not ns:
            assert d not in by
            continue
        assert set(ns)==set(by[d].index)
        w=values(ns,np.full(len(ns),1/cap),sgn,scored[d])["FUSED"]
        err=max(err,float(abs(w-by[d].loc[ns].to_numpy()).max()))
    assert err<=1e-12,err
    return err


def evaluate(phase):
    import rank_risk_parent as stats
    signal=study.calendar(phase)
    frame,schedule,original=study.phase_inputs(phase,signal)
    if phase=="validation":
        sides={s:RULES for s in ("L","S")}
    else:
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        sides={s:[a.split("_")[1]] for s,a in lock["sides"].items()}
    plans={"BASE":{}}
    for d,z in signal.items():
        key,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in original.get((d,key),[])[:cap]}
    trace=[]
    err=None
    if sides:
        scored=scores(phase,signal.index)
        err=bridge(phase,signal,original,scored)
    empty=pd.DataFrame(columns=["PAIR","COST"],dtype=float)
    for side,rules in sides.items():
        raw=pd.read_parquet(ANCHOR/f"{phase}_events.parquet",filters=[("arm","=",side)])
        by={d:g.sort_values("symbol") for d,g in raw.groupby("date")}
        sign=1 if side=="L" else -1
        for a in [side,*[side+"_"+k for k in rules]]:
            plans[a]={}
        for d in signal.index:
            g=by.get(d,raw.iloc[:0])
            ns,b=g.symbol.to_list(),g.desired.to_numpy()
            arms=values(ns,b,sign,scored.get(d,empty))
            plans[side][d]={(sign,n):v for n,v in zip(ns,b)}
            for k in rules:
                plans[side+"_"+k][d]={(sign,n):v for n,v in zip(ns,arms[k])}
                trace.extend(dict(date=d,arm=side+"_"+k,symbol=n,base=o,target=v) for n,o,v in zip(ns,b,arms[k]))
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(trace).to_parquet(p,index=False))
    pairs=[]
    for a in plans:
        pair=study.ledger(OUT,phase,a,frame,schedule,plans[a])
        if a in sides:
            ref=pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",filters=[("arm","=",a)]).set_index(["date","fee"])
            got=pair[0].set_index(["date","fee"])[FIELDS]
            np.testing.assert_allclose(got,ref.loc[got.index,FIELDS],atol=1e-12,rtol=0)
        pairs.append(pair)
    study.finish(OUT,phase,list(plans),pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(path,dtype={"period":str})
    ann=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    w=pd.concat([v[0] for v in pairs])
    wins,rows={},[]
    for s,rules in sides.items():
        ok=[s+"_"+k for k in rules if characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:
            wins[s]=max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee,g in w.groupby("fee"):
            y=g.pivot(index="date",columns="arm",values="net")
            for k in rules:
                a=s+"_"+k
                rows.append(dict(arm=a,fee=fee,**stats.paired(y[a].to_numpy(),y[s].to_numpy())))
    pp=OUT/f"{phase}_pure_pairs.csv"
    save(pp,lambda p:pd.DataFrame(rows,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=wins,metrics=sha(path),pairs=sha(pp),bridge_error=err))


def publish(attempt):
    source=ANCHOR/"source"
    deps=[source/n for n in ("run_characteristic_books.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    deps.extend([RESID/"source/run_residual_path.py",COST/"source/run_cost_basis.py"])
    files=[RESID/"fit.json",RESID/"selection.json",RESID/"net_42.pt",RESID/"net_43.pt",COST/"fit.json",COST/"tree.pkl",cost.DAILY,
           *(characteristic.prior.STANDARD/ph/"weekly.parquet" for ph in ("validation","history")),
           *(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("events","weeks")),
           *(RESID/f"{ph}_events.parquet" for ph in ("validation","test"))]
    study.publish("residual_specialists",attempt,Path(__file__),ROOT/"docs/research_20261203_residual_specialists_protocol.md",deps,files,
                  {"preflight":["fit.json"],"validation":["pure_lock.json","selection.json"],"history":["pure_history.json","complete.json"]},
                  prerequisite=["announcement_drift_a001_history","side_reserve_a001_history"])


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
