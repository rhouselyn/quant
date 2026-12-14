"""Estimate market payoff from contractual calendar dates, with an omission-year ensemble."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT=ROOT/"outputs/side_experts_v1/a001"
ARMS=("GREG","EVENT","YEARS","MIX")
# ChineseLunisolarCalendar.ToDateTime(year,1,1,0,0,0,0), 1999-2027.
SPRING="0216 0205 0124 0212 0201 0122 0209 0129 0218 0207 0126 0214 0203 0123 0210 0131 0219 0208 0128 0216 0205 0125 0212 0201 0122 0210 0129 0217 0206".split()


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def features(dates):
    mid=dates+pd.Timedelta(days=7)
    phase=(mid.dayofyear.to_numpy()-1)/np.where(mid.is_leap_year,366,365)
    month=(mid.day.to_numpy()-1)/mid.days_in_month.to_numpy()
    cols={}
    for label,cycle in (("year",phase),("month",month)):
        for order in (1,2):
            cols[f"{label}_sin{order}"]=np.sin(2*np.pi*order*cycle)
            cols[f"{label}_cos{order}"]=np.cos(2*np.pi*order*cycle)
    springs=pd.to_datetime([str(y)+md for y,md in enumerate(SPRING,1999)],format="%Y%m%d")
    def nearest(anchors):
        anchors=pd.DatetimeIndex(anchors)
        return (mid-anchors[anchors.get_indexer(mid,method="nearest")]).days.to_numpy()
    years=range(1999,2028)
    for name,anchors in (("spring",springs),("national",[pd.Timestamp(y,10,1) for y in years])):
        d=nearest(anchors)
        for offset in (-7,7):
            cols[f"{name}_{offset}"]=np.exp(-.5*((d-offset)/7)**2)
    q=[pd.Timestamp(y,m,1)+pd.offsets.MonthEnd(0) for y in years for m in (3,6,9,12)]
    for name,anchors in (("quarter",q),("april",[pd.Timestamp(y,4,30) for y in years])):
        cols[name]=np.exp(-.5*(nearest(anchors)/14)**2)
    return pd.DataFrame(cols,index=dates)


def solve(x,y):
    z=x-x.mean(0)
    b=np.linalg.solve(z.T@z+52*np.eye(x.shape[1]),z.T@(y-y.mean()))
    return dict(bias=float(y.mean()-x.mean(0)@b),coef=b.tolist())


def preflight():
    d=pd.DatetimeIndex(["2000-01-22","2018-02-02","2026-02-03"])
    np.testing.assert_array_equal(features(d)["spring_-7"],np.ones(3))
    x=features(d).to_numpy()
    y=np.array([.1,0.,-.2])
    assert solve(x,y)==solve(x,y)
    np.testing.assert_allclose(x@solve(x,np.zeros(3))["coef"],0)
    dump("ready.json",dict(date_examples=len(d),fixed_solution=True))


def train():
    f=pd.read_parquet(prior.TRAIN/"labels.parquet")
    use=(f.valid & np.isfinite(f.ret) & f.decision_at.lt(f.entry_at) & f.entry_at.lt(f.exit_at)
         & f.exit_at.le(f.label_available_at) & f.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    wk=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=prior.KEY+["observed"])
    r=f[use].merge(wk[wk.observed][prior.KEY],on=prior.KEY,validate="one_to_one")
    g=np.expm1(r.ret).groupby(r.date)
    y=g.mean()[g.count().ge(30)]
    x=features(y.index).to_numpy(); days=y.index; y=y.to_numpy()
    all_years=sorted(set(days.year))
    models=dict(GREG=solve(x[:,:8],y),EVENT=solve(x,y),YEARS=[
        solve(x[days.year!=yr],y[days.year!=yr]) for yr in all_years])
    dump("fit.json",dict(models=models,omitted=all_years,weeks=len(days),first=str(days[0]),last=str(days[-1])))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms}
    for day,z in signal.items():
        side,cap,sgn=("long",20,1) if z>0 else ("short",10,-1)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,s):1/cap for s in original.get((day,side),[])[:cap]}
    table=[]
    if len(arms)>1:
        d=prior.STANDARD/("validation" if phase=="validation" else "history")
        ranks=prior.stock_ranks(d,signal.index)
        parent=json.loads((PARENT/"fit.json").read_text())
        premium=pd.DataFrame(ranks.to_numpy()@np.array(parent["slopes"]).T,index=ranks.index)
        h=parent["heads"]["PROB"]
        p=prior.prob(prior.design(prior.market_inputs(signal.index),parent["scaling"]),h)
        models=json.loads((OUT/"fit.json").read_text())["models"]
        x=features(signal.index).to_numpy()
        days=frame.groupby("date").borrow_days.first()
        for i,day in enumerate(signal.index):
            v=premium.xs(day) if day in premium.index.get_level_values(0) else premium.iloc[:0].droplevel(0)
            ls,ss=experts[day,"long"],experts[day,"short"]
            def margin(m,prob):
                return ((len(ls)/20+len(ss)/10)*m + len(ss)/10*days[day]*.0835/365
                        + prior.premium(v,ls,prob,20) + prior.premium(v,ss,prob,10))
            intercept=margin(0,h["prior"])
            exposure=len(ls)/20+len(ss)/10
            def sign(f,vec):
                return float(intercept+exposure*(f["bias"]+vec@f["coef"])>=0)
            decisions={"GREG":sign(models["GREG"],x[i,:8]),"EVENT":sign(models["EVENT"],x[i])}
            decisions["YEARS"]=np.mean([sign(c,x[i]) for c in models["YEARS"]])
            index=float(margin((1-p[i])*parent["down"]+p[i]*parent["up"],p[i])>=0)
            decisions["MIX"]=(decisions["EVENT"]+index)/2
            row=dict(date=day)
            for a in arms[1:]:
                w=decisions[a]
                orders[a][day]={(1,s):w/20 for s in ls if w}
                orders[a][day].update({(-1,s):(1-w)/10 for s in ss if w<1})
                row[a]=w
            table.append(row)
    save(OUT/f"{phase}_shares.csv",lambda path:pd.DataFrame(table).to_csv(path,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=PARENT/"source"
    paths=[prior.CONTEXT,PARENT/"fit.json",prior.M6,*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
           *(prior.TRAIN/n for n in ("labels.parquet","weekly.parquet","manifest.json")),
           *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("calendar_payoffs",attempt,Path(__file__),ROOT/"docs/research_20261203_calendar_payoffs_protocol.md",
                  [src/n for n in ("run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],paths,
                  {"preflight":["ready.json"],"train":["fit.json"],"validation":["validation_metrics.csv","selection.json"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="side_experts_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
