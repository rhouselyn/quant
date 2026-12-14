"""Reprice the validated independent short book when choosing long versus short."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_offshore_equity as offshore
import run_side_experts as prior
import run_side_specialist_blends as specialist
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/specialist_risk_budget_v1/a001"
MONTH=ROOT/"outputs/offshore_equity_v1/a001"
ARMS=("INDEX","OFF","DUAL")


def positions(l,s,w):
    return {**{(1,n):w*v for n,v in l.items() if w},**{(-1,n):(1-w)*v for n,v in s.items() if w<1}}


def preflight():
    for w in (0,.5,1):
        z=positions({"x":1.},{"y":.8},w)
        np.testing.assert_allclose(sum(z.values()),w+(1-w)*.8)
    assert json.loads((PARENT/"pure_history.json").read_text())["sides"].get("S")=="S_CASH80"
    save(OUT/"fit.json",lambda p:p.write_text(json.dumps(dict(
        pure_history=sha(PARENT/"pure_history.json"),index=sha(offshore.PARENT/"fit.json"),offshore=sha(MONTH/"fit.json")))))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS,"PURE"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    winner=arms[-1] if phase=="test" and len(arms)>1 else None
    if winner:arms.append("OLD_ON_NEW_DATES")
    frame,schedule,p6,expert=prior.baskets(phase,signal)
    orders={k:{} for k in arms}
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in p6.get((d,side),[])[:cap]}
    trace=[]
    if len(arms)>1:
        alt=specialist.alternatives(phase,frame,signal.index,{"S"})
        pf=json.loads((offshore.PARENT/"fit.json").read_text())
        tested=[k for k in ARMS if k in arms]
        needed={"INDEX","OFF"} if "DUAL" in tested else set(tested)
        forecasts={}
        if "INDEX" in needed:
            h=pf["heads"]["PROB"]
            pr=prior.prob(prior.design(prior.market_inputs(signal.index),pf["scaling"]),h)
            forecasts["INDEX"]=(pr*pf["up"]+(1-pr)*pf["down"],pr)
        if "OFF" in needed:
            model=json.loads((MONTH/"fit.json").read_text())["models"]["OFF"]
            m=offshore.predict(model,offshore.aligned(signal.index,offshore.monthly()))
            forecasts["OFF"]=(m,np.full(len(m),pf["heads"]["PROB"]["prior"]))
        ranks=prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),signal.index)
        residual=pd.DataFrame(ranks.to_numpy()@np.asarray(pf["slopes"]).T,index=ranks.index)
        available=set(ranks.index.get_level_values(0).unique())
        days=frame.groupby("date").borrow_days.first();last=set()
        for i,d in enumerate(signal.index):
            a,b=expert[d,"short"],alt[d,"S"]
            s={n:.8*w for n,w in specialist.merge(a,b,last,10,"STICKY").items()};last=set(a)|set(b)
            l={n:.05 for n in expert[d,"long"]};old={n:.1 for n in a}
            values=residual.xs(d) if d in available else residual.iloc[:0].droplevel(0)
            shares={}
            for k,(m,p) in forecasts.items():
                prem=(1-p[i])*values.iloc[:,0]+p[i]*values.iloc[:,1]
                def payoff(book):
                    w=pd.Series(book,dtype=float)
                    return w.dot(prem.reindex(w.index).fillna(0))+m[i]*w.sum()
                lv=payoff(l);sv=-payoff(s)-sum(s.values())*days[d]*.0835/365
                shares[k]=float(lv>=sv)
                trace.append(dict(date=d,model=k,market=m[i],long=lv,short=sv,short_nominal=sum(s.values()),long_share=shares[k]))
            if "DUAL" in tested:shares["DUAL"]=(shares["INDEX"]+shares["OFF"])/2
            for k in tested:orders[k][d]=positions(l,s,shares[k])
            if "PURE" in arms:orders["PURE"][d]=positions({},s,0.)
            if winner:orders["OLD_ON_NEW_DATES"][d]=positions(l,old,shares[winner])
    save(OUT/f"{phase}_payoffs.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs=[]
    for a in arms:
        pair=study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a=="PURE":
            ref=pd.read_parquet(PARENT/"validation_weeks.parquet",filters=[("arm","=","S_CASH80")])
            for k in ("net","gross_ret","borrow_cost","trading_cost","turnover"):
                np.testing.assert_allclose(pair[0][k],ref[k],rtol=0,atol=1e-12)
        pairs.append(pair)
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src=PARENT/"source"
    files=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    files.extend([PARENT/"complete.json",PARENT/"pure_history.json",PARENT/"validation_weeks.parquet"])
    study.publish("improved_short_routing",attempt,Path(__file__),ROOT/"docs/research_20261203_improved_short_routing_protocol.md",
                  [src/n for n in ("run_side_specialist_blends.py","run_offshore_equity.py","run_characteristic_books.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                         "history":["complete.json","test_metrics.csv"]},prerequisite="specialist_risk_budget_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
