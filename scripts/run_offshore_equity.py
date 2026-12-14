"""Estimate A-share returns from lagged offshore relative performance and price each side."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
INPUTS = ROOT / "outputs/offshore_equity_inputs_v1"
PARENT = ROOT / "outputs/side_experts_v1/a001"
MODELS = ("OFF", "LOCAL", "JOINT")
POLICIES = (*MODELS, "CASH")


def dump(name, value):
    save(OUT/name, lambda p:p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def monthly():
    levels = {}
    for r in json.loads((INPUTS/"sources.json").read_text())["files"]:
        ticker = r["ticker"]
        file = INPUTS/(ticker+".csv")
        assert sha(file)==r["csv_sha"] and sha(INPUTS/(ticker+".html"))==r["source_sha"]
        f = pd.read_csv(file, parse_dates=["asof"])
        f.index = f["asof"].dt.to_period("M")
        assert f.index.equals(pd.period_range(f.index[0],f.index[-1],freq="M")) and (f.wealth>0).all()
        levels[ticker] = np.log(f.wealth)
    levels = pd.DataFrame(levels).dropna().loc["2004-10":]
    result = {}
    for lag in (1, 3, 12):
        change = levels.diff(lag)
        for name, column in (("china",None),("vs_hk","EWH"),("vs_us","IVV")):
            result[name+str(lag)] = change.FXI if column is None else change.FXI-change[column]
    x = pd.DataFrame(result)
    x.index = x.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=32)
    return x


def aligned(days, source):
    return source.reindex(days, method="ffill", tolerance=pd.Timedelta(days=35))


def inputs(days):
    off = aligned(days, monthly())
    local = prior.market_inputs(days)
    return dict(OFF=off, LOCAL=local, JOINT=pd.concat([local,off],axis=1))


def fit(data, y):
    lo, med, hi = np.percentile(data,[25,50,75],axis=0)
    scale = np.where(hi>lo,hi-lo,1.)
    x = np.clip((data.to_numpy()-med)/scale,-4,4)
    z = x-x.mean(0)
    coef = np.linalg.solve(z.T@z+52*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(features=list(data), median=med.tolist(), scale=scale.tolist(),
                bias=float(y.mean()-x.mean(0)@coef), coef=coef.tolist())


def predict(model, data):
    assert list(data)==model["features"]
    z = np.nan_to_num(np.clip((data.to_numpy()-model["median"])/model["scale"],-4,4))
    return model["bias"]+z@model["coef"]


def preflight():
    x = monthly().dropna()
    d = pd.date_range(x.index[9],x.index[18],freq="D")
    cutoff = x.index[15]
    pd.testing.assert_frame_equal(aligned(d,x).loc[:cutoff],aligned(d,x.loc[:cutoff]).loc[:cutoff])
    np.testing.assert_array_equal(aligned(pd.DatetimeIndex([cutoff-pd.Timedelta(days=1)]),x).iloc[0],x.iloc[14])
    y = np.linspace(-.02,.03,25)
    assert fit(x.iloc[:25],y)==fit(x.iloc[:25],y)
    dump("ready.json",dict(source_months=len(x),delay_days=32))


def train():
    labels = pd.read_parquet(prior.TRAIN/"labels.parquet")
    valid = (labels.valid & np.isfinite(labels.ret) & labels.decision_at.lt(labels.entry_at)
             & labels.entry_at.lt(labels.exit_at) & labels.exit_at.le(labels.label_available_at)
             & labels.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    obs = pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=prior.KEY+["observed"])
    f = labels[valid].merge(obs[obs.observed][prior.KEY],on=prior.KEY,validate="one_to_one")
    groups = np.expm1(f.ret).groupby(f.date)
    y = groups.mean()[groups.count().ge(30)]
    mats = inputs(y.index)
    matched = mats["JOINT"].dropna().index
    assert len(matched)>450
    models = {k:fit(v.loc[matched],y.loc[matched].to_numpy()) for k,v in mats.items()}
    dump("fit.json",dict(models=models,matched=len(matched),first=str(matched[0]),last=str(matched[-1])))


def evaluate(phase):
    signal = study.calendar(phase)
    arms = ["BASE",*POLICIES,"L","S","L_CASH","S_CASH"]
    if phase=="test":
        arms = study.phase_arms(OUT,phase,POLICIES)
        lock = json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        for side in lock["sides"]:
            arms.extend([side,side+"_CASH"])
    frame, schedule, p6, experts = prior.baskets(phase,signal)
    orders = {k:{} for k in arms}
    for day,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sign,s):1/cap for s in p6.get((day,side),[])[:cap]}
    records = []
    if len(arms)>1:
        data = inputs(signal.index)
        model = json.loads((OUT/"fit.json").read_text())["models"]
        needed = {a if a in MODELS else "JOINT" for a in arms[1:] if a not in ("L","S")}
        forecasts = {k:predict(model[k],data[k]) for k in needed}
        parent = json.loads((PARENT/"fit.json").read_text())
        ranks = prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),signal.index)
        residual = pd.DataFrame(ranks.to_numpy()@np.array(parent["slopes"]).T,index=ranks.index)
        days = frame.groupby("date").borrow_days.first()
        for i,day in enumerate(signal.index):
            values = residual.xs(day) if day in residual.index.get_level_values(0) else residual.iloc[:0].droplevel(0)
            ls,ss = experts[day,"long"],experts[day,"short"]
            p = parent["heads"]["PROB"]["prior"]
            lp,sp = prior.premium(values,ls,p,20),prior.premium(values,ss,p,10)
            positions={"L":{(1,s):1/20 for s in ls},"S":{(-1,s):1/10 for s in ss},"cash":{}}
            for a in arms[1:]:
                if a in ("L","S"):
                    action=a
                else:
                    k=a if a in MODELS else "JOINT"
                    m=forecasts[k][i]
                    leg={"L":len(ls)/20*m+lp,"S":-len(ss)/10*(m+days[day]*.0835/365)-sp,"cash":0.}
                    choices=["cash",a[0]] if a.endswith("_CASH") else (["L","S","cash"] if a=="CASH" else ["L","S"])
                    action=max(choices,key=leg.get)
                    records.append(dict(date=day,arm=a,action=action,market=m,long=leg["L"],short=leg["S"]))
                orders[a][day]=positions[action]
    save(OUT/f"{phase}_actions.csv",lambda p:pd.DataFrame(records).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    gate=characteristic.pure_gate
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in POLICIES and gate(t,a,"BASE"),lambda t,a:gate(t,a,"BASE"))
    t=pd.read_csv(OUT/f"{phase}_metrics.csv",dtype={"period":str})
    sides=[s for s in ("L","S") if s+"_CASH" in arms and gate(t,s+"_CASH",s)]
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=sides,metrics=sha(OUT/f"{phase}_metrics.csv")))


def publish(attempt):
    src=ROOT/"outputs/net_wealth_books_v1/a001/source"
    files=[*INPUTS.glob("*.html"),*INPUTS.glob("*.csv"),INPUTS/"sources.json",PARENT/"fit.json",
           prior.CONTEXT,prior.M6,*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
           *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history")),
           *(prior.TRAIN/n for n in ("weekly.parquet","labels.parquet","manifest.json"))]
    study.publish("offshore_equity",attempt,Path(__file__),ROOT/"docs/research_20261203_offshore_equity_protocol.md",
                  [src/n for n in ("run_side_experts.py","run_characteristic_books.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","pure_lock.json"],
                         "history":["complete.json","pure_history.json"]},prerequisite="side_book_attribution_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
