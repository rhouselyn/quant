"""Estimate the next payoff of the fixed P6 books from observable market and peer-relative states."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
P6 = ROOT/"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU"
UNIVERSE = ROOT/"data/sw_580_observed_features_2000_fri_path30/universe.csv"
SEEDS = (42,43,44,45,46)
ARMS = ("JOINT","FACTORED","TRANSITION")
STOCK = ["ret1","ret5","d_on","vol5"]
MARKET = ["market_ret1","market_ret4","market_ret12","market_vol20","breadth","activity"]
PARTS = ["market","long_industry","short_industry","long_stock","short_stock"]
KEY = ["date","symbol"]
CUTOFF = pd.Timestamp("2018",tz="Asia/Shanghai")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def state(parts):
    return int(2*(parts[0]>=0))+int(parts[3]+parts[4]>=0)


def observations(g,ls,ss,macro,industry):
    """The predictor uses only same-day features. Payoffs are separately marked by their availability."""
    names = g.index
    sectors = industry.reindex(names)
    assert sectors.notna().all()
    if len(ls)<20 or len(ss)<10 or macro.isna().any():
        return None
    x = list(macro[MARKET])
    known = np.isfinite(g.score_long)&np.isfinite(g.score_short)
    pool = g.loc[known]
    if pool.empty:
        return None
    group = sectors.reindex(pool.index)
    centered = pool[STOCK]-pool[STOCK].groupby(group).transform("mean")
    assert set(ls+ss)<=set(pool.index)
    for leg in (ls,ss):
        x.extend(centered.loc[leg].mean().tolist())
        x.append(float(sectors.loc[leg].value_counts(normalize=True).pow(2).sum()))
    if not np.isfinite(x).all():
        return None
    r = pool.long_r.fillna(0.)
    mean = r.mean()
    sect = r.groupby(group).mean()
    il,is_ = [sectors.loc[leg].map(sect).mean()-mean for leg in (ls,ss)]
    lr,sr = r.loc[ls].mean(),pool.short_r.reindex(ss).fillna(0.).mean()
    money = np.asarray([mean,il,is_,lr-mean-il,sr-mean-is_])
    np.testing.assert_allclose([money[[0,1,3]].sum(),money[[0,2,4]].sum()],[lr,sr],rtol=0,atol=1e-12)
    return np.asarray(x),money


def estimate(x,y):
    classes = np.asarray(sorted(set(y)))
    assert len(classes) in (2,4)
    centers = np.asarray([x[y==k].mean(0) for k in classes])
    cov = LedoitWolf().fit(x-centers[y]).covariance_
    inv = np.linalg.pinv(cov,hermitian=True)
    return dict(means=centers.tolist(),precision=inv.tolist(),prior=((np.bincount(y)+1)/(len(y)+len(classes))).tolist())


def prob(z,emission,prior_=None):
    m = np.asarray(emission["means"])
    inv = np.asarray(emission["precision"])
    likelihood = m@inv@z-.5*np.sum((m@inv)*m,axis=1)
    return softmax(likelihood+np.log(emission["prior"] if prior_ is None else prior_))


def previous(rows,now,day):
    return next(((d,c) for d,at,c in reversed(rows) if d<day and pd.notna(at) and at<now),None)


def classes(x,kind,fit,last,d):
    z = np.clip((x-fit["center"])/fit["spread"],-4,4)
    if kind=="FACTORED":
        pm = prob(z[:len(MARKET)],fit["market"])
        ps = prob(z[len(MARKET):],fit["stock"])
        return np.outer(pm,ps).ravel()
    weights = None
    if kind=="TRANSITION" and last is not None:
        distance = (d-last[0]).days//7
        assert distance>=1
        if distance<=8:
            weights = np.linalg.matrix_power(np.asarray(fit["transition"]),distance)[last[1]]
    return prob(z,fit["joint"],weights)


def preflight():
    d = pd.date_range("2013-01-04",periods=10,freq="W-FRI")
    records = [(t,t.tz_localize("Asia/Shanghai")+pd.Timedelta(days=10,hours=18),i%4) for i,t in enumerate(d)]
    now = d[6].tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
    a = previous(records,now,d[6])
    b = previous([(t,u,k if u<now else 3-k) for t,u,k in records],now,d[6])
    assert a==b and a[0]==d[4]
    assert [state(np.array([m,0,0,r,0])) for m in (-1.,1.) for r in (-1.,1.)]==[0,1,2,3]
    dump("ready.json",dict(separate_states=True,feedback_clock=True,roster_identity=sha(UNIVERSE)))


def training_rows():
    cols = KEY+["score_long","score_short","long_r","short_r","short_ok","amount","decision_at",
                "label_available_at","fold_cutoff",*STOCK]
    frame = None
    for s in SEEDS:
        path = P6/f"seed{s}/oof_source.parquet"
        assert sha(path)==json.loads((P6/f"seed{s}/input_manifest.json").read_text(encoding="utf8"))["oof"]
        f = pd.read_parquet(path,columns=cols if frame is None else KEY+["score_long","score_short"]).set_index(KEY).sort_index()
        if frame is None:
            frame = f.copy()
        assert frame.index.equals(f.index)
        for side in ("long","short"):
            col = "score_"+side
            assert frame[col].notna().equals(f[col].notna())
            frame[f"{side}_{s}"] = f[col].groupby(level="date").rank(ascending=side=="short",method="first")
    dates = pd.read_parquet(prior.TRAIN/"sessions.parquet").set_index("date")
    macro = pd.read_csv(prior.TRAIN/"market_features.csv",parse_dates=["date"]).set_index("date")
    industry = pd.read_csv(UNIVERSE).set_index("symbol").industry_id
    rows = []
    for d,tmp in frame.groupby(level="date",sort=True):
        g = tmp.droplevel("date")
        cal = dates.loc[d]
        assert g.fold_cutoff.le(g.decision_at).all()
        ok = g.label_available_at.notna() & (g.label_available_at>=cal.exit_at) & (g.label_available_at<CUTOFF)
        if not (cal.decision_at<cal.entry_at<cal.exit_at<CUTOFF) or not ok.any():
            continue
        g = g.copy()
        g[["long_r","short_r"]] = g[["long_r","short_r"]].where(ok)
        valid = g[g.score_long.notna()&g.score_short.notna()]
        liq = valid.amount.where(valid.amount.gt(0)).rank(pct=True).gt(.6)&valid.short_ok
        ls = valid[[f"long_{s}" for s in SEEDS]].sum(1).sort_values(kind="stable").head(20).index.tolist()
        ss = valid.loc[liq,[f"short_{s}" for s in SEEDS]].sum(1).sort_values(kind="stable").head(10).index.tolist()
        if not ls or not ss or g.long_r.reindex(ls).notna().mean()<.8 or g.short_r.reindex(ss).notna().mean()<.8:
            continue
        result = observations(g,ls,ss,macro.loc[d],industry)
        if result is not None:
            rows.append((d,g.loc[ok,"label_available_at"].max(),*result))
    return rows


def train():
    rows = training_rows()
    dates,known,x,money = zip(*rows)
    assert len(rows)>270 and max(known)<CUTOFF
    a = np.stack(x)
    q,center,t = np.percentile(a,[25,50,75],axis=0)
    spread = np.maximum(t-q,1e-6)
    x = np.clip((a-center)/spread,-4,4)
    y = np.stack(money)
    labels = np.asarray([state(r) for r in y])
    count = np.bincount(labels,minlength=4)
    assert min(count)>=12
    trans = np.ones((4,4))
    for i in range(1,len(rows)):
        if (dates[i]-dates[i-1]).days==7:
            trans[labels[i-1],labels[i]]+=1
    means = [(y[labels==k].sum(0)+13*y.mean(0))/(count[k]+13) for k in range(4)]
    tape = pd.DataFrame(y,columns=PARTS).assign(date=dates,known=known,state=labels)
    save(OUT/"training_payoffs.parquet",lambda p:tape.to_parquet(p,index=False))
    dump("fit.json",dict(weeks=len(y),state_counts=count.tolist(),center=center.tolist(),spread=spread.tolist(),
                         transition=(trans/trans.sum(1,keepdims=True)).tolist(),means=np.asarray(means).tolist(),
                         joint=estimate(x,labels),market=estimate(x[:,:len(MARKET)],labels//2),
                         stock=estimate(x[:,len(MARKET):],labels%2),last_label=str(max(known)),
                         targets=sha(OUT/"training_payoffs.parquet")))


def phase_rows(phase):
    sig = study.calendar(phase)
    frame,schedule,rosters = study.phase_inputs(phase,sig)
    snap = prior.STANDARD/("validation" if phase=="validation" else "history")
    mac = pd.read_csv(snap/"market_features.csv",parse_dates=["date"]).set_index("date")
    industry = pd.read_csv(UNIVERSE).set_index("symbol").industry_id
    rows = []
    for d,tmp in frame.groupby("date",sort=True):
        g = tmp.set_index("symbol").copy()
        g["long_r"] = g.long_r.where(g.long_entry,0.)
        g["short_r"] = g.short_r.where(g.short_entry,0.)
        ls,ss = rosters.get((d,"long"),[])[:20],rosters.get((d,"short"),[])[:10]
        v = observations(g,ls,ss,mac.loc[d],industry)
        if v is not None:
            row = schedule.loc[schedule.date.eq(d)].iloc[0]
            known = max(row.exit_at.normalize()+pd.Timedelta(hours=18),g.label_available_at.max())
            rows.append((d,known,state(v[1]),v[0],(row.exit_at-row.entry_at).days,ls,ss))
    return sig,frame,schedule,rosters,rows


def evaluate(phase):
    arms = ["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    if len(arms)>1:
        sig,frame,schedule,rosters,rows = phase_rows(phase)
    else:
        sig = study.calendar(phase)
        frame,schedule,rosters = study.phase_inputs(phase,sig)
        rows = []
    plans = {a:{d:{} for d in sig.index} for a in arms}
    for d,z in sig.dropna().items():
        side,sg,cap = ("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d] = {(sg,n):1/cap for n in rosters.get((d,side),[])[:cap]}
    if len(arms)>1:
        fit = json.loads((OUT/"fit.json").read_text())
        assert sha(OUT/"training_payoffs.parquet")==fit["targets"]
        tr = pd.read_parquet(OUT/"training_payoffs.parquet",columns=["date","known","state"])
        history = list(tr.itertuples(index=False,name=None))
        if phase=="test":
            history.extend((d,k,s) for d,k,s,*_ in phase_rows("validation")[4])
        trace = []
        for d,k,realized,x,days,ls,ss in rows:
            now = d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
            last = previous(history,now,d)
            for a in arms[1:]:
                probabilities = classes(x,a,fit,last,d)
                parts = probabilities@np.asarray(fit["means"])
                l = parts[[0,1,3]].sum()
                s = -parts[[0,2,4]].sum()-.0835*days/365
                side = 1 if l>=s else -1
                assets = ls if side==1 else ss
                plans[a][d] = {(side,n):1/len(assets) for n in assets}
                trace.append(dict(date=d,arm=a,long_value=l,short_value=s,side=side,previous=last[0] if last else None,
                                  previous_state=last[1] if last else None,**dict(zip(PARTS,parts)),
                                  **{f"p{i}":float(v) for i,v in enumerate(probabilities)}))
            history.append((d,k,realized))
        save(OUT/f"{phase}_signals.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src = ROOT/"outputs/marked_sleeves_v1/a001/source"
    files = [UNIVERSE,*(prior.TRAIN/n for n in ("sessions.parquet","market_features.csv")),
             *(prior.STANDARD/ph/"market_features.csv" for ph in ("validation","history")),
             *(P6/f"seed{s}"/n for s in SEEDS for n in ("oof_source.parquet","input_manifest.json"))]
    study.publish("p6_payoff_states",attempt,Path(__file__),ROOT/"docs/research_20261203_p6_payoff_states_protocol.md",
                  [src/n for n in ("run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],files,
                  {"preflight":["ready.json"],"train":["fit.json","training_payoffs.parquet"],
                   "validation":["selection.json","validation_signals.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="rank_risk_a005_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        with threadpool_limits(limits=1):
            {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),
             "history":lambda:evaluate("test")}[sys.argv[1]]()
