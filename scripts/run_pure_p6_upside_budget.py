"""Preserve P6 short exposure and constrain the projected upside loss of tilted positions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog

import hybrid_book_benchmark as bench
import pure_sleeve_study as pure
import run_pure_hybrid_rosters as transfer
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
RULES=("TAIL","UPTAIL","DUAL105")
PANEL=ROOT/"outputs/pure_daily_backbone_v1/a001"
TILT=ROOT/"outputs/pure_hybrid_rosters_v1/a001"
DAYS=252
FRACTION=.15


def price_paths(raw):
    op=raw.pivot(index="date",columns="symbol",values="open").sort_index()
    amt=raw.pivot(index="date",columns="symbol",values="volume").reindex_like(op)
    op=op.where(amt.gt(0)&op.gt(0))
    returns=(op/op.shift(5)-1).clip(-.4,.4)
    return returns,returns.mean(1).where(returns.count(1)>=30)


def expected_loss(sample,weight):
    v=sample@weight
    n=max(1,int(np.ceil(len(v)*FRACTION)))
    return float(np.sort(v)[-n:].mean())


def solve(sample,market,base,target,rule):
    keep=np.isfinite(market)&(np.isfinite(sample)@base>=.8*base.sum()-1e-12)
    rr=np.where(np.isfinite(sample[keep]),sample[keep],market[keep,None])
    up=rr[market[keep]>0]
    if len(rr)<126 or len(up)<35:
        return target.copy(),dict(coverage=int(len(rr)),up_days=int(len(up)),limited=False)
    scenarios={"TAIL":[rr],"UPTAIL":[up],"DUAL105":[rr,up]}[rule]
    allowance=1.05 if rule=="DUAL105" else 1.
    n=len(base)
    count=2*n+sum(1+len(x) for x in scenarios)
    blocks=[]
    limits=[]
    for sign in (1.,-1.):
        a=np.zeros((n,count));a[:,:n]=sign*np.eye(n);a[:,n:2*n]=-np.eye(n)
        blocks.append(a);limits.extend(sign*target)
    bounds=[(.5*v,1.5*v) for v in base]+[(0,None)]*n
    start=2*n
    for v in scenarios:
        k=len(v)
        part=np.zeros((k+1,count))
        part[:k,:n]=v
        part[:,start]=-1.
        part[-1,start]=1.
        part[:k,start+1:start+1+k]=-np.eye(k)
        part[-1,start+1:start+1+k]=1/max(1,int(np.ceil(k*FRACTION)))
        cap=expected_loss(v,base)
        blocks.append(part)
        limits.extend([0.]*k+[cap+max(0.,cap)*(allowance-1)])
        bounds.extend([(None,None)]+[(0,None)]*k)
        start+=1+k
    c=np.zeros(count);c[n:2*n]=1
    eq=np.zeros((1,count));eq[0,:n]=1
    result=linprog(c,A_ub=np.vstack(blocks),b_ub=np.asarray(limits),A_eq=eq,b_eq=[base.sum()],bounds=bounds,method="highs")
    assert result.success,result.message
    w=result.x[:n].copy()
    w*=base.sum()/w.sum()
    assert np.all(w>0) and np.isclose(w.sum(),base.sum(),rtol=0,atol=1e-12)
    for s in scenarios:
        threshold=expected_loss(s,base)
        assert expected_loss(s,w)<=threshold+max(0.,threshold)*(allowance-1)+1e-8
    return w,dict(coverage=len(rr),up_days=len(up),limited=True,tail0=expected_loss(rr,base),
                  tail_proposed=expected_loss(rr,target),tail_final=expected_loss(rr,w),up0=expected_loss(up,base),
                  up_proposed=expected_loss(up,target),up_final=expected_loss(up,w),active_remain=float(abs(w-base).sum()))


def evaluate(phase):
    selected=pure.requested(OUT,phase,RULES)["S"]
    dates=study.calendar(phase).index
    f,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=dates))
    book=transfer.roster(phase)["S"]
    baseline=study.ledger(OUT,phase,"S",f,schedule,transfer.as_orders(dates,book,-1))
    results={"S":[baseline]}
    mh=TILT/f"{phase}_weeks.parquet"
    complete=pure.read(TILT/"complete.json")
    assert sha(mh)==complete["files"][mh.name]
    expected=pd.read_parquet(mh,filters=[("arm","=","S")]).set_index(["fee","date"])
    np.testing.assert_allclose(baseline[0].set_index(["fee","date"]).net,expected.net,atol=1e-12,rtol=0)
    records=[]
    if selected:
        proposed=TILT/f"{phase}_weights.parquet"
        assert sha(proposed)==complete["files"][proposed.name]
        u=pd.read_parquet(proposed,filters=[("arm","=","S_CONV100")])
        by={d:g.set_index("symbol").target for d,g in u.groupby("date")}
        raw=pd.read_parquet(transfer.daily.QUOTES,columns=["date","symbol","open","volume"],filters=[
            ("date",">=",dates[0]-pd.Timedelta(days=490)),("date","<=",dates[-1])])
        paths,market=price_paths(raw)
        orders={a:{} for a in selected}
        for d in dates:
            if d not in book:
                for k in selected:
                    orders[k][d]={}
                continue
            x=book[d].sort_index()
            a=by[d].loc[x.index]
            risk=paths.loc[:d,x.index].tail(DAYS)
            m=market.reindex(risk.index).to_numpy()
            for k in selected:
                w,diag=solve(risk.to_numpy(),m,x.to_numpy(),a.to_numpy(),k)
                orders[k][d]={(-1,s):v for s,v in zip(x.index,w)}
                records.append(dict(date=d,arm=k,**diag))
        for k in selected:
            results["S"].append(study.ledger(OUT,phase,"S_"+k,f,schedule,orders[k]))
    save(OUT/f"{phase}_risk.parquet",lambda p:pd.DataFrame(records).to_parquet(p,index=False))
    pure.finish(OUT,phase,results)


def preflight():
    rng=np.random.default_rng(42)
    common=rng.standard_normal(252)*.012
    x=common[:,None]*np.array([.3,.7,1.3])+rng.standard_normal((252,3))*.003
    b=np.repeat(1/3,3);a=np.array([.22,.32,.46])
    for k in RULES:
        w,diag=solve(x,common,b,a,k)
        assert diag["limited"] and np.isclose(w.sum(),1.,rtol=0,atol=1e-12)
        assert max(np.abs(w-a))>0
    pure.dump(OUT/"fit.json",dict(model=sha(TILT/"complete.json"),lookback=DAYS,tail_fraction=FRACTION,rules=RULES))


def publish():
    t=TILT/"source"
    deps=[t/n for n in ("run_pure_hybrid_rosters.py","run_pure_daily_backbone.py","hybrid_book_benchmark.py",
                        "run_pure_backbone_extension.py","run_pure_tail_long_execution.py","run_pure_long_persistence.py",
                        "run_pure_long_net_training.py","run_pure_backbone_execution.py","pure_sleeve_study.py",
                        "run_cross_rank_expert.py","rank_risk_parent.py")]
    inputs=[transfer.daily.QUOTES,TILT/"complete.json"]
    for ph in ("validation","test"):
        inputs.extend([TILT/f"{ph}_weights.parquet",TILT/f"{ph}_weeks.parquet",
                       bench.BENCH/f"{ph}.json",bench.BENCH/f"{ph}_orders.parquet"])
    study.publish("pure_p6_upside_budget","a001",Path(__file__),ROOT/"docs/research_20261204_pure_p6_upside_budget_protocol.md",
                  deps,inputs,{"preflight":["fit.json"],"validation":["selection.json","validation_risk.parquet"],
                               "history":["complete.json","test_metrics.csv"]},prerequisite="pure_hybrid_rosters_a001_history")


if __name__=="__main__":
    torch.set_num_threads(2)
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    else:
        evaluate("test" if a=="history" else a)

