"""Combine a monthly foreign equity opinion and three faster economic forecasts."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_expert_consensus as fast
import run_offshore_equity as slow
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
MONTH=ROOT/"outputs/offshore_equity_v1/a001"
WEEK=ROOT/"outputs/expert_consensus_v1/a001"
ARMS=("HALVES","CONFIRM")


def shares(slow_vote,fast_votes):
    majority=fast_votes.sum(axis=1)>=2
    return dict(HALVES=(slow_vote+fast_votes.mean(axis=1))/2,
                CONFIRM=np.where(majority==slow_vote,slow_vote,.5))


def preflight():
    grid=np.array(list(itertools.product((0,1),repeat=4)))
    allocations=shares(grid[:,0],grid[:,1:])
    for tag,v in allocations.items():
        np.testing.assert_allclose(v+shares(1-grid[:,0],1-grid[:,1:])[tag],1)
        assert min(v)==0 and max(v)==1
    parent_ids=[sha(p/"fit.json") for p in (MONTH,WEEK)]
    save(OUT/"fit.json",lambda p:p.write_text(json.dumps(dict(truth_table=len(grid),parent_ids=parent_ids)),encoding="utf8"))


def slow_opinion(phase,dates,expert,days):
    fit=json.loads((MONTH/"fit.json").read_text())["models"]["OFF"]
    m=slow.predict(fit,slow.aligned(dates,slow.monthly()))
    pf=json.loads((fast.P/"fit.json").read_text())
    ranks=prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),dates)
    residual=pd.DataFrame(ranks.to_numpy()@np.asarray(pf["slopes"]).T,index=ranks.index)
    prob=pf["heads"]["PROB"]["prior"]
    votes=[]
    for i,day in enumerate(dates):
        v=residual.xs(day) if day in residual.index.get_level_values(0) else residual.iloc[:0].droplevel(0)
        ls,ss=expert[day,"long"],expert[day,"short"]
        l=m[i]*len(ls)/20+prior.premium(v,ls,prob,20)
        s=-(m[i]+days[day]*.0835/365)*len(ss)/10-prior.premium(v,ss,prob,10)
        votes.append(int(l>=s))
    return np.array(votes)


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6,expert=prior.baskets(phase,signal)
    positions={a:{} for a in arms}
    if len(arms)>1:
        hours=frame.groupby("date").borrow_days.first()
        slow_vote=slow_opinion(phase,signal.index,expert,hours)
        f=fast.margins(phase,signal.index,expert,hours)
        fast_votes=np.stack([f[k+"_long"].ge(f[k+"_short"]) for k in ("index","domestic","overseas")],axis=1)
        if phase=="validation":
            raw=pd.read_csv(MONTH/"validation_actions.csv",parse_dates=["date"]).query("arm=='OFF'").set_index("date")
            np.testing.assert_array_equal(slow_vote,raw.loc[signal.index].action.eq("L"))
            cap=pd.read_csv(WEEK/"validation_forecast.csv",parse_dates=["date"]).set_index("date")
            np.testing.assert_allclose(fast_votes.mean(axis=1),cap.loc[signal.index,"CAPITAL"],rtol=0,atol=1e-15)
        allocation=shares(slow_vote,fast_votes)
        trace=pd.DataFrame(fast_votes,index=signal.index,columns=["index","breadth","volatility"]).assign(month=slow_vote)
        for a in arms[1:]:
            trace[a]=allocation[a]
        save(OUT/f"{phase}_votes.csv",lambda p:trace.to_csv(p))
    for i,(day,z) in enumerate(signal.items()):
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        positions["BASE"][day]={} if pd.isna(z) else {(sgn,s):1/cap for s in p6.get((day,side),[])[:cap]}
        for a in arms[1:]:
            w=allocation[a][i]
            positions[a][day]={(1,s):w/20 for s in expert[day,"long"] if w}
            positions[a][day].update({(-1,s):(1-w)/10 for s in expert[day,"short"] if w<1})
    replay=[study.ledger(OUT,phase,a,frame,schedule,positions[a]) for a in arms]
    study.finish(OUT,phase,arms,replay,prior.gate,prior.gate)


def publish(attempt):
    inputs=[]
    for folder in (MONTH,WEEK):
        inputs.extend(Path(p) for p in json.loads((folder/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(folder/"source"))
        inputs.extend([folder/"fit.json",folder/"complete.json"])
    inputs.extend([MONTH/"validation_actions.csv",WEEK/"validation_forecast.csv"])
    w=WEEK/"source";m=MONTH/"source"
    study.publish("horizon_votes",attempt,Path(__file__),ROOT/"docs/research_20261203_horizon_votes_protocol.md",
                  [m/"run_offshore_equity.py",m/"run_characteristic_books.py",*[w/n for n in ("run_expert_consensus.py",
                   "run_breadth_payoffs.py","run_overseas_risk.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]],
                  list(dict.fromkeys(inputs)),{"preflight":["fit.json"],"validation":["selection.json","validation_votes.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="offshore_equity_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
