"""Keep every stock ranker, basket representation and payoff readout together."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
CACHE = ROOT / "outputs/directional_2018"
SEEDS = (42,43,44)
ARMS = ("VALUE","REGRET","DUAL")
CONTROL = ("NATIVE_LONG","NATIVE_SHORT","NATIVE_HALF")


def dump(name, value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def cache(seed):
    return CACHE/("features.npz" if seed==42 else f"features_s{seed}.npz")


def extract(seed, context, labels=None):
    with np.load(cache(seed),allow_pickle=False) as f:
        dates=pd.DatetimeIndex(f["dates"])
        symbols=pd.Index(f["symbols"])
        selected=dates.intersection(context.index.get_level_values(0).unique()).sort_values()
        idx=dates.get_indexer(selected)
        assert (idx>=0).all() and symbols.is_unique
        available=f["available"][idx]
        scores=f["score"][idx]
        z=f["z"][idx]
    X=[];Y=[];books=[]
    for i, day in enumerate(selected):
        g=context.xs(day).reindex(symbols)
        ok=available[i]&np.isfinite(scores[i])
        liq=g.amount.where(ok & g.amount.gt(0)).rank(pct=True).gt(.6).to_numpy()
        borrow=liq & g.short_ok.fillna(False).to_numpy(bool)
        long=np.flatnonzero(ok); short=np.flatnonzero(ok & borrow)
        long=long[np.lexsort((symbols.to_numpy()[long],-scores[i,long]))][:20]
        short=short[np.lexsort((symbols.to_numpy()[short],scores[i,short]))][:10]
        def pool(mask):
            part=z[i,mask]
            return part.mean(axis=0,dtype=float) if len(part) else np.zeros(z.shape[-1])
        X.append(np.concatenate([pool(long),pool(short),pool(ok)]))
        names=(symbols[long].tolist(),symbols[short].tolist())
        books.append(names)
        if labels is not None:
            y=labels.xs(day) if day in labels.index.get_level_values(0) else pd.Series(dtype=float)
            l,s=[y.reindex(ns) for ns in names]
            Y.append([l.fillna(0).sum()/20,-s.fillna(0).sum()/10] if l.notna().sum()>=16 and s.notna().sum()>=8
                     else [np.nan,np.nan])
    x=np.array(X)
    assert np.isfinite(x).all() and x.shape==(len(selected),384)
    return selected,x,books,np.array(Y)


def normalize(x,fit):
    return np.clip((x-fit["center"])/fit["scale"],-5,5)


def side_columns(side):
    return np.r_[np.arange(128)+side*128,np.arange(256,384)]


def solve(x,y):
    center=x.mean(0)
    scale=x.std(0)
    fit=dict(center=center.tolist(),scale=np.where(scale>1e-6,scale,1.).tolist(),value=[])
    a=normalize(x,fit)
    for side in (0,1):
        b=a[:,side_columns(side)]
        mean=b.mean(0)
        b=b-mean
        beta=np.linalg.solve(b.T@b+len(b)*np.eye(b.shape[1]), b.T@(y[:,side]-y[:,side].mean()))
        fit["value"].append(dict(bias=float(y[:,side].mean()-mean@beta),beta=beta.tolist()))
    gap=y[:,0]-y[:,1]+.0835*7/365
    lr=LogisticRegression(C=.02,solver="lbfgs",max_iter=1000,tol=1e-9)
    lr.fit(a,gap>0,sample_weight=abs(gap)/abs(gap).mean())
    assert lr.n_iter_[0]<1000
    fit["regret"]=dict(bias=lr.intercept_.item(),beta=lr.coef_[0].tolist())
    return fit


def preflight():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(64,384)); y=rng.normal(scale=.04,size=(64,2))
    a=solve(x,y)
    assert a==solve(x,y)
    gap=y[:,0]-y[:,1]+.0835*7/365
    assert np.isclose((2*(abs(gap)*(gap>0)).sum()/abs(gap).sum()-1)*abs(gap).mean(),gap.mean())
    dump("ready.json",dict(identical_refit=True,regret_identity=True,files={str(cache(s)):sha(cache(s)) for s in SEEDS}))


def train():
    d=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=["date","symbol","amount","observed"])
    d=d[d.date.lt("2018-01-01")].set_index(prior.KEY)
    d["amount"]=d.amount.where(d.observed)
    d["short_ok"]=True
    l=pd.read_parquet(prior.TRAIN/"labels.parquet")
    v=(l.valid & np.isfinite(l.ret) & l.decision_at.lt(l.entry_at) & l.entry_at.lt(l.exit_at) & l.exit_at.le(l.label_available_at)
       & l.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    label=np.expm1(l[v].set_index(prior.KEY).ret)
    fits={}
    for s in SEEDS:
        days,x,_,y=extract(s,d,label)
        ok=np.isfinite(y).all(axis=1)
        assert ok.sum()>600
        fits[str(s)]=dict(model=solve(x[ok],y[ok]),weeks=int(ok.sum()),first=str(days[ok][0].date()),last=str(days[ok][-1].date()))
        print("native",s,ok.sum(),flush=True)
    dump("fit.json",dict(fits=fits,last_available=str(l.loc[v,"label_available_at"].max())))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS,*CONTROL] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal)
    orders={a:{day:{} for day in signal.index} for a in arms}
    for day,z in signal.items():
        side,cap,sign=("long",20,1) if z>0 else ("short",10,-1)
        if pd.notna(z):
            orders["BASE"][day]={(sign,s):1/cap for s in original.get((day,side),[])[:cap]}
    records=[]
    costs=frame.groupby("date").borrow_days.first()*.0835/365
    context=frame.set_index(prior.KEY)[["amount","short_ok"]]
    fits=json.loads((OUT/"fit.json").read_text())["fits"]
    for s in (SEEDS if len(arms)>1 else ()):
        d,x,books,_=extract(s,context)
        np.testing.assert_array_equal(d,signal.index)
        fit=fits[str(s)]["model"]
        x=normalize(x,fit)
        values=[x[:,side_columns(j)]@v["beta"]+v["bias"] for j,v in enumerate(fit["value"])]
        regret=x@fit["regret"]["beta"]+fit["regret"]["bias"]
        for i,day in enumerate(d):
            longs,shorts=books[i]
            lp=values[0][i]*len(longs)/20
            sp=(values[1][i]-costs[day])*len(shorts)/10
            v=float(lp>=sp);r=float(regret[i]>=0)
            records.append(dict(date=day,seed=s,n_long=len(longs),n_short=len(shorts),long_payoff=lp,short_payoff=sp,regret=regret[i]))
            for arm in arms[1:]:
                share={"VALUE":v,"REGRET":r,"DUAL":.5*(v+r),"NATIVE_LONG":1.,"NATIVE_SHORT":0.,"NATIVE_HALF":.5}[arm]
                wk=orders[arm][day]
                for names,cap,frac,sign in ((longs,20,share,1),(shorts,10,1-share,-1)):
                    if frac:
                        for name in names:
                            key=(sign,name)
                            wk[key]=wk.get(key,0.)+frac/(3*cap)
    save(OUT/f"{phase}_heads.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src=ROOT/"outputs/side_experts_v1/a001/source"
    files=[*(cache(s) for s in SEEDS),*[prior.TRAIN/n for n in ("weekly.parquet","labels.parquet","manifest.json")]]
    study.publish("native_sleeves",attempt,Path(__file__),ROOT/"docs/research_20261203_native_sleeves_protocol.md",
                  [src/n for n in ("run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],files,
                  {"preflight":["ready.json"],"train":["fit.json"],"validation":["validation_metrics.csv","selection.json"],
                   "history":["complete.json","test_metrics.csv"]})


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
