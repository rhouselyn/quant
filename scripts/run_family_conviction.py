"""Forecast the realized relative payoff using families' agreement on each book."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import run_architecture_ballots as ballots
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT / "outputs/architecture_ballots_v1/a001"
SHORT = ballots.tail.PARENT
ARMS = ("HARD", "SOFT", "CASES")
FEATURES = ["L_support", "L_jaccard", "S_support", "S_jaccard"]


def agreement(ref, groups):
    if not sum(ref.values()):
        return np.nan, np.nan
    support = np.mean([np.mean([sum(w for n,w in ref.items() if n in member) / sum(ref.values())
                               for member in group]) for group in groups])
    def jaccard(x, y):
        return len(x & y) / max(1, len(x | y))
    overlap = np.mean([np.mean([jaccard(x,y) for x in first for y in second])
                       for first,second in combinations(groups,2)])
    return support, overlap


def percentiles(raw):
    scores = np.full(raw.shape,np.nan)
    for i,row in enumerate(raw):
        prior_rows = raw[max(0,i-52):i]
        for j,x in enumerate(row):
            hist = prior_rows[:,j]
            hist = hist[np.isfinite(hist)]
            if len(hist)>=26 and np.isfinite(x):
                scores[i,j]=((hist<x).sum()+.5*(hist==x).sum())/len(hist)
    return scores


def decisions(frame):
    pct=percentiles(frame[FEATURES].to_numpy())
    dates=frame.index.to_numpy(dtype="datetime64[ns]")
    exits=frame.exit_at.to_numpy(dtype="datetime64[ns]")
    spread=frame.spread.to_numpy()
    result=[]
    for i,p in enumerate(pct):
        hard=soft=cases=.5
        donors=[]; estimate=np.nan
        if np.isfinite(p).all():
            advantage=p[:2].mean()-p[2:].mean()
            hard=.5 if advantage==0 else float(advantage>0)
            soft=.5+.5*advantage
            ids=np.arange(max(0,i-104),i)
            ids=ids[(exits[ids]<dates[i]) & np.isfinite(pct[ids]).all(axis=1) & np.isfinite(spread[ids])]
            if len(ids)>=12:
                order=np.argsort(np.linalg.norm(pct[ids]-p,axis=1),kind="stable")
                donors=ids[order[:12]]
                assert np.all(exits[donors]<dates[i])
                estimate=float(spread[donors].mean())
                cases=.5 if estimate==0 else float(estimate>0)
        result.append(dict(date=frame.index[i],HARD=hard,SOFT=soft,CASES=cases,estimate=estimate,
                           donor_dates=",".join(frame.index[j].date().isoformat() for j in donors),
                           **dict(zip(("pct_"+k for k in FEATURES),p))))
    return pd.DataFrame(result).set_index("date")


def preflight():
    a,b=agreement({"A":.75,"B":.25},[[{"A"},{"B"}],[{"A","C"}]])
    np.testing.assert_allclose([a,b],[.625,.25])
    dates=pd.date_range("2010-01-01",periods=65,freq="7D")
    f=pd.DataFrame(np.random.default_rng(42).normal(size=(65,4)),index=dates,columns=FEATURES)
    f["spread"]=np.sin(np.arange(65));f["exit_at"]=dates+pd.Timedelta(days=10)
    g=f.copy();g.loc[dates[48]:,"spread"]+=1000;g.loc[dates[51]:,FEATURES]+=500
    pd.testing.assert_frame_equal(decisions(f).iloc[:50],decisions(g).iloc[:50])
    assert (decisions(f).iloc[:26][list(ARMS)]==.5).all().all()
    save(OUT/"fit.json",lambda p:p.write_text(json.dumps(dict(families=ballots.FAMILIES,lookback=52,neighbors=12))))


def load_books(phase,days):
    shorts=pd.read_parquet(SHORT/f"{phase}_events.parquet",filters=[("arm","=","S_CASH80")],
                           columns=["date","symbol","desired"])
    short={d:g.set_index("symbol").desired.to_dict() for d,g in shorts.groupby("date")}
    frame,schedule,original,expert=prior.baskets(phase,study.calendar(phase))
    refs={d:({n:.05 for n in expert[d,"long"]},short.get(d,{})) for d in days}
    return frame,schedule,original,refs


def observations(phase,days,refs):
    cols={}
    for idx,s in enumerate(("L","S")):
        raw={f:ballots.source(f,phase,s) for f in ballots.FAMILIES}
        cols[s]=[agreement(refs[d][idx],[[set(raw[f].get((d,m),{})) for m in ms]
                                         for f,ms in ballots.FAMILIES.items()]) for d in days]
    obs=pd.DataFrame(np.column_stack([cols["L"],cols["S"]]),index=days,columns=FEATURES)
    shadow=[ballots.reference(s,phase).query("fee==10").set_index("date").reindex(days) for s in ("L","S")]
    obs["exit_at"]=pd.to_datetime(shadow[1].exit_at,utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    obs["spread"]=shadow[0].net-shadow[1].net
    assert obs[["spread","exit_at"]].notna().all().all()
    return obs


def position(books,share):
    l,s=books
    return {**{(1,n):share*w for n,w in l.items() if share>0},
            **{(-1,n):(1-share)*w for n,w in s.items() if share<1}}


def evaluate(phase):
    signal=study.calendar(phase);days=signal.index
    arms=["BASE",*ARMS,"LONG","SHORT"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original,refs=load_books(phase,days)
    plans={a:{} for a in arms}
    if len(arms)>1:
        obs=observations(phase,days,refs)
        prefix=pd.read_parquet(OUT/"validation_observations.parquet") if phase=="test" else obs.iloc[:0]
        picked=decisions(pd.concat([prefix,obs])).loc[days]
        save(OUT/f"{phase}_observations.parquet",lambda p:obs.to_parquet(p))
        save(OUT/f"{phase}_choices.csv",lambda p:picked.to_csv(p))
        for d in days:
            for a in arms[1:]:
                share=1. if a=="LONG" else (0. if a=="SHORT" else picked.at[d,a])
                plans[a][d]=position(refs[d],share)
    for d,z in signal.items():
        side,sign,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,side),[])[:cap]}
    pairs=[]
    for a in arms:
        pair=study.ledger(OUT,phase,a,frame,schedule,plans[a])
        if a in ("LONG","SHORT"):
            ballots.check(pair[0],ballots.reference(a[0],phase))
        pairs.append(pair)
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src=PARENT/"source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    files=[Path(p) for p in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(p).is_relative_to(src)]
    study.publish("family_conviction",attempt,Path(__file__),ROOT/"docs/research_20261203_family_conviction_protocol.md",
                  deps,[*files,PARENT/"complete.json"],{"preflight":["fit.json"],
                  "validation":["selection.json","validation_observations.parquet","validation_choices.csv"],
                  "history":["complete.json","test_metrics.csv"]},prerequisite="architecture_ballots_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
