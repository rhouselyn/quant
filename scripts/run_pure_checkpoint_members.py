"""Trade one side at a time using the cross-sectional ranks of actual checkpoint cohorts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import softmax
from scipy.stats import rankdata

import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
RULES = ("STATIC","VOTE","LEARN","HALF")
COHORTS = ((1,2),(3,4,5),(6,7,8))
PAIR = ROOT/"outputs/rank_ensemble_v1/PAIR_REPLACE"


def sources(phase):
    out = ROOT/"outputs"
    b0 = out/"dataset_v2/standard_v1/scores/research_B0_F0_s42_a1"
    return {
        "B0":[b0/f"{phase}.parquet",*[out/f"rolling_anchor_seeds_v1/seed{s}/B0/direct_scores/{phase}.parquet" for s in range(43,47)]],
        "P6":[out/f"p6_muon_seeds_v1/seed{s}/scores/P6_MUON_SQRELU/{phase}.parquet" for s in range(42,47)],
        "M6":[out/f"m6_history_v1/scores/research_M6FROZEN_F0_s{s}_a1/{phase}.parquet" for s in (42,43,44)],
        "DYT":[out/f"dyt_cs_followup_v1/scores/DYT_SELF_s{s}/{phase}.parquet" for s in (42,43,44)]}


def percent(a,mask):
    values = np.where(mask,np.asarray(a,dtype=float),np.nan)
    return rankdata(values,axis=-1,nan_policy="omit")/np.maximum(np.isfinite(values).sum(-1,keepdims=True),1)


def forecasts(paths,days,syms,masks,sign):
    shape = (len(days),len(syms))
    components = []
    for path in paths:
        fields = ["date","symbol","epoch","score"]
        if "available" in pq.ParquetFile(path).schema.names:
            fields.append("available")
        f = pd.read_parquet(path,columns=fields)
        f["date"] = pd.to_datetime(f.date)
        f = f[f.date.isin(days)]
        if "available" in f:
            f = f[f.available]
        blocks = []
        assert set(f.epoch.unique())==set(range(1,9))
        for _,g in f.groupby("epoch",sort=True):
            a = g.pivot(index="date",columns="symbol",values="score").reindex(index=days,columns=syms).to_numpy()
            assert a.shape==shape
            blocks.append(percent(sign*a,masks))
        z = np.stack(blocks)
        components.append(np.stack([np.mean(z[np.asarray(ids)-1],axis=0) for ids in COHORTS]))
    return np.mean(np.stack(components),axis=0)


def build_panel(phase,side,frame,days):
    sgn = 1 if side=="L" else -1
    syms = pd.Index(sorted(frame.symbol.unique()))
    def pivot(f,k):
        return f.pivot(index="date",columns="symbol",values=k).reindex(index=days,columns=syms)
    ok = (pivot(frame,"score_long").notna() & pivot(frame,"score_short").notna())
    if sgn<0:
        a = pivot(frame,"amount").where(ok)
        ok &= (a.where(a>0).rank(axis=1,pct=True)>.6)&pivot(frame,"short_ok").eq(True)
    masks = ok.to_numpy()
    cohorts,labels,priors = [],[],[]
    members = sources(phase)
    family = ("B0","P6") if sgn>0 else ("M6","DYT","P6")
    for name in family:
        y = forecasts(members[name],days,syms,masks,sgn)
        cohorts.extend(y)
        labels.extend([name+"_"+str(idx[0])+"_"+str(idx[-1]) for idx in COHORTS])
        priors.extend([1/3]*3)
    if sgn>0:
        f = pd.read_parquet(PAIR/phase/"full_L20.parquet",columns=["date","symbol","score_long"])
        cohorts.append(percent(pivot(f,"score_long"),masks))
        labels.append("PAIR");priors.append(1.)
    z = np.stack(cohorts,axis=1)
    prior = np.array(priors)/sum(priors)
    return syms,z,labels,prior,masks


def sample_weights(records,now,prior):
    past = [v for ts,v in records if ts<now][-52:]
    if len(past)<13:
        return prior.copy(),len(past)
    # Shrink one year's observed excess payoff toward a zero edge with 26 neutral weeks.
    skill = np.sum(past,axis=0)/(len(past)+26)
    return softmax(np.log(prior)+np.clip(skill/.5,-3,3)),len(past)


def evaluate(phase):
    selected = pure.requested(OUT,phase,RULES)
    by_side,trace = {},[]
    dates = pd.DatetimeIndex(pure.incumbent(phase,"L")[0].date.unique()).sort_values()
    frame,schedule,_ = study.phase_inputs(phase,pd.Series(0.,index=dates))
    for side,rules in selected.items():
        base = pure.incumbent(phase,side)
        by_side[side] = [base]
        if not rules:
            continue
        code,cap,budget = (1,20,1.) if side=="L" else (-1,10,.8)
        syms,z,labels,prior,masks = build_panel(phase,side,frame,dates)
        original = {d:g.set_index("symbol").desired.to_dict() for d,g in base[1].groupby("date")}
        sign = "long" if code>0 else "short"
        value = frame[sign+"_r"].where(frame[sign+"_entry"],0.).fillna(0.)*code*100
        r = frame.assign(pay=value).pivot(index="date",columns="symbol",values="pay").reindex(index=dates,columns=syms).to_numpy()
        rec = []
        if phase=="test":
            observed = pd.read_parquet(OUT/f"validation_{side}_feedback.parquet")
            rec = [(v[0],np.array(v[1:])) for v in observed[["known",*labels]].itertuples(index=False,name=None)]
        feedback = []
        plans = {k:{} for k in rules}
        for i,d in enumerate(dates):
            now = d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
            wt,n = sample_weights(rec,now,prior)
            use = np.flatnonzero(masks[i]&np.isfinite(z[i]).all(0))
            for k in rules:
                plans[k][d] = {}
            if len(use)<cap:
                continue
            scores = z[i][:,use]
            top = np.argsort(-scores,axis=1,kind="stable")[:,:cap]
            votes = np.zeros_like(scores)
            np.put_along_axis(votes,top,1.,axis=1)
            def score(k):
                if k=="VOTE":
                    return prior@votes+1e-4*(prior@scores)
                return (prior if k=="STATIC" else wt)@scores
            for k in rules:
                ix = use[np.argsort(-score(k),kind="stable")[:cap]]
                w = dict.fromkeys(syms[ix],budget/cap)
                if k=="HALF":
                    orig = original.get(d,{})
                    w = {s:(w.get(s,0.)+orig.get(s,0.))/2 for s in sorted(w.keys()|orig.keys())}
                plans[k][d] = {(code,s):v for s,v in w.items()}
            nextpay = r[i,use][top].mean(1)-r[i,use].mean()
            known = schedule.iloc[i].exit_at.normalize()+pd.Timedelta(hours=18)
            available = frame.loc[frame.date.eq(d),"label_available_at"].max()
            if pd.notna(available):
                known = max(known,available)
            assert known>now and np.isfinite(nextpay).all()
            rec.append((known,nextpay))
            feedback.append(dict(date=d,known=known,**dict(zip(labels,nextpay))))
            trace.extend(dict(date=d,side=side,member=name,weight=w,prior=p,mature=n) for name,w,p in zip(labels,wt,prior))
        save(OUT/f"{phase}_{side}_feedback.parquet",lambda p:pd.DataFrame(feedback).to_parquet(p,index=False))
        for k in rules:
            by_side[side].append(study.ledger(OUT,phase,side+"_"+k,frame,schedule,plans[k]))
    if trace:
        save(OUT/f"{phase}_weights.parquet",lambda p:pd.DataFrame(trace).to_parquet(p,index=False))
    pure.finish(OUT,phase,by_side)


def preflight():
    base = np.array([.5,.5])
    time = pd.Timestamp("2016-01-01",tz="Asia/Shanghai")
    inputs = [(time-pd.Timedelta(days=i),np.array([.5,-.5])) for i in range(1,21)]
    a,n = sample_weights(inputs,time,base)
    b,_ = sample_weights([*inputs,(time,np.array([-1e4,1e4]))],time,base)
    np.testing.assert_array_equal(a,b)
    assert n==20 and a[0]>.5 and np.isclose(a.sum(),1.)
    pure.dump(OUT/"fit.json",dict(cohorts=COHORTS,lookback=52,shrinkage=26,warmup=13,causal_check=True))


def publish():
    files = pure.inputs()
    for ph in ("validation","test"):
        files += [PAIR/ph/"full_L20.parquet",*[p for ps in sources(ph).values() for p in ps]]
    src = ROOT/"scripts"
    study.publish("pure_checkpoint_members","a001",Path(__file__),ROOT/"docs/research_20261204_pure_checkpoint_members_protocol.md",
                  [src/"pure_sleeve_study.py",src/"run_cross_rank_expert.py",ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py"],
                  files,{"preflight":["fit.json"],"validation":["selection.json","validation_weights.parquet"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    action = sys.argv[1]
    if action in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[action]()
    else:
        evaluate("test" if action=="history" else action)
