"""Replay economic votes, net payoff estimates and equal, independent strategy sleeves."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_breadth_payoffs as breadth
import run_overseas_risk as overseas
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
P = ROOT / "outputs/side_experts_v1/a001"
B = ROOT / "outputs/breadth_payoffs_v1/a003"
G = ROOT / "outputs/overseas_risk_v1/a001"
ARMS = ("CAPITAL", "MAJORITY", "PAYOFF")


def dump(name, obj):
    save(OUT / name, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def allocate(arm, margins):
    n = int(np.sum(margins >= 0))
    if arm == "CAPITAL":
        return n / 3
    if arm == "MAJORITY":
        return float(n >= 2)
    return float(margins.mean() >= 0)


def preflight():
    for a in ARMS:
        assert allocate(a,np.ones(3)) == 1 and allocate(a,-np.ones(3)) == 0
    d = np.array([.01,.02,-.04])
    assert [allocate(a,d) for a in ARMS] == [2/3,1.,0.]
    ids = {str(p):sha(p) for p in (P/"fit.json",B/"fit.json",G/"fit.json",B/"MEAN.pt",G/"GLOBAL.pt")}
    dump("fit.json",dict(identities=ids, methods=["EXPERT_PROB","MEAN","GLOBAL"]))


def margins(phase, dates, expert, days):
    pf, bf, gf = [json.loads((folder / "fit.json").read_text()) for folder in (P, B, G)]
    x = prior.design(prior.market_inputs(dates), pf["scaling"])
    p = prior.prob(x, pf["heads"]["PROB"])
    m = (1 - p) * pf["down"] + p * pf["up"]
    ranks = prior.stock_ranks(prior.STANDARD / ("validation" if phase == "validation" else "history"), dates)
    values = pd.DataFrame(ranks.to_numpy() @ np.asarray(pf["slopes"]).T, index=ranks.index)
    local, groups, _ = breadth.panel(breadth.daily(dates.min()-pd.Timedelta(days=120),dates.max()),False)
    idx = local.index.get_indexer(dates,method="pad")
    assert (idx >= 0).all()
    local, groups = local.iloc[idx].set_axis(dates), groups.iloc[idx].set_axis(dates)
    foreign, _ = overseas.external(dates)
    by_group = []
    for directory, mode, features, fit in ((B,"MEAN",local,bf),(G,"GLOBAL",foreign,gf)):
        state = fit["models"][mode]
        assert list(features) == (bf["features"] if mode == "MEAN" else state["features"])
        x = breadth.design(features, state["scaling"])
        model = nn.Linear(x.shape[1], 4)
        assert sha(directory/(mode+".pt")) == state["sha256"]
        model.load_state_dict(torch.load(directory/(mode+".pt"),weights_only=True)["net"])
        with torch.no_grad():
            by_group.append(model(x).numpy().astype(float)/100)
    records = []
    for i, day in enumerate(dates):
        v = values.xs(day) if day in values.index.get_level_values(0) else values.iloc[:0].droplevel(0)
        record = dict(date=day)
        for side, cap, sign in (("long",20,1),("short",10,-1)):
            names = expert[day,side]
            cost = len(names)/cap * days[day]*.0835/365 if sign < 0 else 0.
            record["index_"+side] = sign*(m[i]*len(names)/cap + prior.premium(v,names,p[i],cap)) - cost
            k = groups.loc[day].reindex(names).fillna(-1).to_numpy(int)
            for name, a in zip(("domestic","overseas"),by_group):
                g = a[i]
                record[name+"_"+side] = sign*np.where(k>=0,g[np.maximum(k,0)],g.mean()).sum()/cap-cost
        records.append(record)
    predictions = pd.DataFrame(records).set_index("date")
    if phase == "validation":
        for name, path, col, arm, prefix in (
                ("index",P/"validation_predictions.csv","arm","EXPERT_PROB","expected_"),
                ("domestic",B/"validation_decisions.csv","arm","MEAN",""),
                ("overseas",G/"validation_forecasts.csv","model","GLOBAL","")):
            raw = pd.read_csv(path,parse_dates=["date"]).set_index("date")
            parent = raw[raw[col].eq(arm)].loc[dates]
            for side in ("long","short"):
                np.testing.assert_allclose(predictions[name+"_"+side],parent[prefix+side],atol=1e-7,rtol=0)
    return predictions


def evaluate(phase):
    signal = study.calendar(phase)
    arms = ["BASE",*ARMS] if phase == "validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original,experts = prior.baskets(phase,signal)
    orders = {arm:{} for arm in arms}
    pred = pd.DataFrame(index=signal.index)
    if len(arms) > 1:
        pred = margins(phase,signal.index,experts,frame.groupby("date").borrow_days.first())
    for day, z in signal.items():
        side,cap,sign = ("long",20,1) if z > 0 else ("short",10,-1)
        orders["BASE"][day] = {} if pd.isna(z) else {(sign,s):1/cap for s in original.get((day,side),[])[:cap]}
        for arm in arms[1:]:
            row = pred.loc[day]
            delta = np.array([row[n+"_long"]-row[n+"_short"] for n in ("index","domestic","overseas")])
            share = allocate(arm,delta)
            pred.loc[day,arm] = share
            orders[arm][day] = {(1,s):share/20 for s in experts[day,"long"] if share}
            orders[arm][day].update({(-1,s):(1-share)/10 for s in experts[day,"short"] if share < 1})
    save(OUT/f"{phase}_forecast.csv",lambda path:pred.to_csv(path))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:breadth.better(t,a,"BASE"),lambda t,a:breadth.better(t,a,"BASE"))


def publish(attempt):
    # The overseas batch seals all shared code and data dependencies.
    src = G/"source"
    inputs = [Path(p) for p in json.loads((G/"manifest.json").read_text())["files"]
              if not Path(p).is_relative_to(src)]
    inputs += [P/"fit.json",P/"validation_predictions.csv",B/"fit.json",B/"MEAN.pt",B/"validation_decisions.csv",
               G/"fit.json",G/"GLOBAL.pt",G/"validation_forecasts.csv",prior.CONTEXT,
               *(prior.STANDARD / p / "weekly.parquet" for p in ("validation","history"))]
    for directory in (P,B,G):
        required = json.loads((directory/"complete.json").read_text())["files"]
        assert sha(directory/"fit.json") == required["fit.json"]
    study.publish("expert_consensus",attempt,Path(__file__),ROOT/"docs/research_20261203_expert_consensus_protocol.md",
                  [src/n for n in ("run_breadth_payoffs.py","run_side_experts.py","run_overseas_risk.py",
                                   "run_cross_rank_expert.py","rank_risk_parent.py")],inputs,
                  {"preflight":["fit.json"],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="overseas_risk_a001_history")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
