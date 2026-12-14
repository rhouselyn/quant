"""Reduce long risk in multi-horizon market declines while retaining the frozen stock alpha."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
PRIOR = ROOT / "outputs/cost_basis_v1/a001"
DATA = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
ARMS = ("BASE","CASH","BETA","HYBRID","ALPHA")


def dump(name, obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def panel(path, end):
    t=pd.read_parquet(path,columns=["date","symbol","ret1","observed"],filters=[("date","<=",pd.Timestamp(end))])
    rets=np.expm1(t.ret1.where(t.observed)).clip(-.4,.4)
    return t.assign(simple=rets).pivot(index="date",columns="symbol",values="simple").sort_index().dropna(how="all")


def market_states(wide):
    market=wide.mean(axis=1)
    log=np.log1p(market)
    trend=pd.DataFrame({f"trend_{n}":np.expm1(log.rolling(n).sum()) for n in (4,13,52)})
    trend["weak"]=trend.lt(0).all(axis=1)
    return market,trend


def down_beta(wide, market, day, names):
    window=wide.loc[:day,names].tail(104)
    m=market.loc[window.index]
    window=window[m.lt(0)]
    m=m.loc[window.index]
    a=window.to_numpy()
    ok=np.isfinite(a)
    count=ok.sum(0)
    exposure=m.to_numpy()[:,None]
    center=(ok*exposure).sum(0)/np.maximum(count,1)
    x=(exposure-center)*ok
    denom=(x**2).sum(0)
    beta=np.divide((np.nan_to_num(a)*x).sum(0),denom,out=np.full(len(names),np.nan),where=(count>=13)&(denom>1.e-12))
    fill=np.nanmedian(beta) if np.isfinite(beta).any() else 0.
    return np.where(np.isfinite(beta),beta,fill)


def budget(raw, beta, active, arm):
    if not active or arm=="ALPHA":
        return raw.copy()
    if arm=="CASH":
        return .75*raw
    rank=pd.Series(-beta).rank().to_numpy()
    safety=(2*rank-1)/len(rank)-1
    w=raw*(1+.35*safety)
    w*=raw.sum()/w.sum()
    return w if arm=="BETA" else .5*(w+.75*raw)


def preflight():
    ref=json.loads((PRIOR/"complete.json").read_text())
    assert ref["selected"]=="MODEL"
    for phase in ("validation","test"):
        file=f"{phase}_events.parquet"
        assert sha(PRIOR/file)==ref["files"][file]
    rng=np.random.default_rng(42)
    d=pd.date_range("2008-01-04",periods=155,freq="W-FRI")
    m=pd.Series(rng.normal(-.01,.025,len(d)),index=d)
    wide=pd.DataFrame({0:2*m,1:m,2:.5*m},index=d)
    np.testing.assert_allclose(down_beta(wide,m,d[120],list(wide)),[2,1,.5])
    im=market_states(wide)[1].iloc[:121]
    wide.iloc[121:]=.3
    pd.testing.assert_frame_equal(im,market_states(wide)[1].iloc[:121])
    np.testing.assert_allclose(down_beta(wide,m,d[120],list(wide)),[2,1,.5])
    w=budget(np.ones(3)/3,np.array([2,1,.5]),True,"BETA")
    assert np.isclose(w.sum(),1.) and w[0]<w[1]<w[2]
    dump("ready.json",dict(prefix=True,known_beta=True,source_hashes=True))


def bind():
    f=json.loads((PRIOR/"fit.json").read_text())
    assert sha(PRIOR/"tree.pkl")==f["tree_sha"]
    dump("fit.json",dict(tree_sha=f["tree_sha"],parent_fit=sha(PRIOR/"fit.json"),new_gradient_steps=0))


def improves_alpha(t, name):
    if name=="ALPHA": return False
    m=t[t.period.eq("all")].set_index(["arm","fee"]).max_drawdown
    return bool((m.loc[name]<m.loc["ALPHA"]-1.e-12).any())


def evaluate(phase):
    sig=study.calendar(phase)
    frame,schedule,rosters=study.phase_inputs(phase,sig)
    arms=study.phase_arms(OUT,phase,ARMS)
    plan={a:{} for a in arms}
    if len(arms)>1:
        cols=["date","arm","side","symbol","desired"]
        events=pd.read_parquet(PRIOR/f"{phase}_events.parquet",columns=cols,filters=[("arm","=","MODEL")])
        parent={d:g.set_index(["side","symbol"]).desired for d,g in events.groupby("date")}
        src=DATA/("validation" if phase=="validation" else "history")/"weekly.parquet"
        wide=panel(src,sig.index.max())
        market,trend=market_states(wide)
        state=trend.reindex(sig.index,method="pad")
        save(OUT/f"{phase}_states.csv",lambda p:state.assign(direction=sig).to_csv(p))
    for day,logit in sig.items():
        if pd.isna(logit):
            for a in arms: plan[a][day]={}
            continue
        side,n,sign=("long",20,1) if logit>0 else ("short",10,-1)
        names=rosters[day,side][:n]
        keys=[(sign,s) for s in names]
        plan["BASE"][day]={k:1/n for k in keys}
        if len(arms)==1: continue
        assert set(keys)==set(parent[day].index)
        raw=parent[day].reindex(keys).to_numpy()
        assert np.isclose(raw.sum(),len(names)/n)
        active=bool(sign==1 and state.at[day,"weak"])
        beta=down_beta(wide,market,day,names) if active else None
        for arm in arms[1:]:
            plan[arm][day]=dict(zip(keys,budget(raw,beta,active,arm)))
    pairs=[study.ledger(OUT,phase,arm,frame,schedule,plan[arm]) for arm in arms]
    if phase=="validation":
        w=pairs[arms.index("ALPHA")][0].set_index(["date","fee"])
        orig=pd.read_parquet(PRIOR/"validation_weeks.parquet").query("arm=='MODEL'").set_index(["date","fee"])
        np.testing.assert_allclose(w.net,orig.loc[w.index,"net"],atol=1.e-12,rtol=0)
    study.finish(OUT,phase,arms,pairs,extra_validation_gate=improves_alpha)


def publish(attempt):
    src=PRIOR/"source"
    deps=[src/"rank_risk_parent.py",src/"run_cross_rank_expert.py"]
    inputs=[PRIOR/v for v in ("tree.pkl","fit.json","complete.json","validation_events.parquet","test_events.parquet","validation_weeks.parquet")]
    inputs.extend(DATA/phase/"weekly.parquet" for phase in ("validation","history"))
    study.publish("trend_defense",attempt,Path(__file__),ROOT/"docs/research_20261202_trend_defense_protocol.md",deps,inputs,
                  {"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="cost_basis_a001_history")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish": publish(sys.argv[2])
        else: {"preflight":preflight,"train":bind,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
