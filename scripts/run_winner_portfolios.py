"""Allocate capital to five independently selected portfolios using their actual targets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
MEMBERS = [("breadth_payoffs","a003","MEAN"), ("calendar_payoffs","a001","YEARS"),
           ("side_specialist_blends","a003","AVG"), ("horizon_votes","a001","HALVES"),
           ("margin_flows","a001","FINANCE")]
ARMS = ("EQUAL","AGREE","CONTEXT")
FIELDS = ["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]


def members():
    for name, attempt, arm in MEMBERS:
        yield name, ROOT/"outputs"/(name+"_v1")/attempt, arm


def dump(name, obj):
    save(OUT/name, lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def votes(z):
    direction = np.sign(np.where(np.abs(z)<1e-12,0.,z))
    winner = np.sign(direction.sum())
    if winner == 0:
        return np.full(len(z), 1/len(z))
    yes = direction == winner
    return yes / yes.sum()


def contextual(z, decisions, exits, exposure, net, d):
    close = d.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15)
    prior_week = np.flatnonzero((exits < close) & (decisions < d))[-104:]
    if not len(prior_week):
        return np.full(len(z),1/len(z)), prior_week
    distances = np.abs(exposure[prior_week]-z).sum(1)
    near = prior_week[np.lexsort((-prior_week,distances))[:26]]
    scores = net[near]-net[near].mean(1,keepdims=True)
    edge = scores.sum(0)/(len(near)+13)
    return softmax(edge/.01), near


def merge(raw, weights):
    position = {}
    for targets, fraction in zip(raw,weights):
        for (s,n),v in targets.items():
            position[n] = position.get(n,0.) + s*v*fraction
    return {(1 if v>0 else -1,n):abs(v) for n,v in position.items() if abs(v)>1e-12}


def preflight():
    states = []
    for name,p,arm in members():
        selection = json.loads((p/"selection.json").read_text())
        complete = json.loads((p/"complete.json").read_text())
        assert selection["selected"] == arm == complete["selected"] and not complete["historical_gate"]
        for phase in ("validation","test"):
            for k in ("events","weeks"):
                file = f"{phase}_{k}.parquet"
                assert sha(p/file)==complete["files"][file]
        states.append(dict(name=name,arm=arm,selection=sha(p/"selection.json")))
    assert merge([{(1,"a"):1.},{(-1,"a"):1.}], [.5,.5]) == {}
    np.testing.assert_array_equal(votes(np.array([1.,1.,0.,-1.,1.])),[1/3,1/3,0,0,1/3])
    days = pd.date_range("2015-01-02",periods=6,freq="7D")
    exits = days.tz_localize("Asia/Shanghai")+pd.Timedelta(days=10,hours=9)
    z = np.zeros((6,5))
    n = np.zeros((6,5))
    w,idx = contextual(z[-1],days,exits,z,n,days[-1])
    n[4:]=100
    np.testing.assert_array_equal(w,contextual(z[-1],days,exits,z,n,days[-1])[0])
    assert idx.tolist()==[3,2,1,0]
    dump("fit.json",dict(members=states,neighbors=26,window=104,prior=13,scale=.01))


def load_phase(phase, signal):
    independent, target, balances = [],[],[]
    for name,p,arm in members():
        f = pd.read_parquet(p/f"{phase}_events.parquet",columns=["date","symbol","side","desired"],filters=[("arm","=",arm)])
        assert not f.duplicated(["date","side","symbol"]).any()
        orders = {d:{(s,n):v for n,s,v in zip(g.symbol,g.side,g.desired)} for d,g in f.groupby("date")}
        target.append(orders)
        balances.append([sum(s*v for (s,n),v in orders.get(d,{}).items()) for d in signal.index])
        w = pd.read_parquet(p/f"{phase}_weeks.parquet",filters=[("arm","=",arm)])
        w = w.set_index(["date","fee"]).sort_index()
        np.testing.assert_array_equal(w.xs(10,level="fee").index,signal.index)
        independent.append(w)
    rows = [w.xs(10,level="fee") for w in independent]
    exits = pd.DatetimeIndex(rows[0].exit_at)
    for w in rows[1:]:
        np.testing.assert_array_equal(w.exit_at,exits)
    net = np.stack([w.net.to_numpy() for w in rows],axis=1)
    before_trade = np.stack([(w.gross_ret-w.borrow_cost).to_numpy() for w in rows],axis=1)
    return target,np.array(balances).T,net,exits,before_trade,independent


def evaluate(phase):
    signal = study.calendar(phase)
    arms = ["BASE",*ARMS,"ORACLE"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6 = study.phase_inputs(phase,signal)
    plans = {a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,cap = ("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d] = {} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        target,z,net,exits,before_trade,independent = load_phase(phase,signal)
        days, x, y, maturity = signal.index,z,net,exits
        if phase=="test" and "CONTEXT" in arms:
            v = study.calendar("validation")
            _,vx,vy,ve,_,_ = load_phase("validation",v)
            days,x,y,maturity = v.index.append(days),np.vstack([vx,x]),np.vstack([vy,y]),ve.append(maturity)
        if phase=="validation":
            for (name,p,arm), by_day, ref in zip(members(),target,independent):
                got,_ = study.ledger(OUT,phase,name,frame,schedule,{d:by_day.get(d,{}) for d in signal.index})
                got = got.set_index(["date","fee"])[FIELDS]
                np.testing.assert_allclose(got,ref.loc[got.index,FIELDS],rtol=0,atol=1e-12)
            corr = pd.DataFrame(net,columns=[m[0] for m in MEMBERS]).corr()
            save(OUT/"validation_member_correlations.csv",lambda p:corr.to_csv(p))
        trace = []
        for i,d in enumerate(signal.index):
            raw = [r.get(d,{}) for r in target]
            for a in arms[1:]:
                used = []
                if a=="AGREE":
                    weights = votes(z[i])
                elif a=="CONTEXT":
                    weights,used = contextual(z[i],days,maturity,x,y,d)
                elif a=="ORACLE":
                    weights = np.eye(5)[np.argmax(before_trade[i])]
                else:
                    weights = np.full(5,.2)
                plans[a][d] = merge(raw,weights)
                last = maturity[used].max() if len(used) else None
                trace.append(dict(date=d,arm=a,neighbors=len(used),latest_exit=last,
                                  **{"w_"+m[0]:w for m,w in zip(MEMBERS,weights)},
                                  **{"z_"+m[0]:b for m,b in zip(MEMBERS,z[i])}))
        save(OUT/f"{phase}_allocations.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    p = ROOT/"outputs/breadth_payoffs_v1/a003/source"
    deps = [p/n for n in ("run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    files = [base/f for _,base,_ in members() for f in ("selection.json","complete.json","validation_events.parquet",
             "validation_weeks.parquet","test_events.parquet","test_weeks.parquet")]
    study.publish("winner_portfolios",attempt,Path(__file__),ROOT/"docs/research_20261203_winner_portfolios_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","validation_member_correlations.csv","validation_allocations.csv"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite=[f"{n}_{a}_history" for n,a,_ in MEMBERS])


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
