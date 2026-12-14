"""Forecast which long basket wins, updating only from already matured weekly returns."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT = study.ROOT
OUT = Path(__file__).resolve().parent.parent
B0 = ROOT / "outputs/linear_seed_ensemble_v1"
B0_OOF = ROOT / "outputs/tail_rerank_v1/oof_source.parquet"
P6 = ROOT / "outputs/p6_muon_linear_seeds_v1"
P6_OOF = P6 / "P6_MUON_SQRELU/seed42/oof_source.parquet"
ARMS = ("BASE", "EDGE", "NET", "SELECT", "TREND", "AGREE")
CHAR = ["ret1", "ret5", "vol20", "amount_z20"]
FEATURES = ["overlap", "b0_churn", "p6_churn", *CHAR, "market_ret1", "market_vol20"]


def dump(name, obj):
    save(OUT / name, lambda p:p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"))


def equal(names):
    return {s: 1/20 for s in names}


def churn(a, b):
    return sum(abs(a.get(s,0.)-b.get(s,0.)) for s in a.keys()|b.keys())


def example(g, b0, p6, prior):
    assert len(b0)==len(p6)==20 and len(set(b0))==len(set(p6))==20
    b, p = equal(b0), equal(p6)
    index = g.set_index("symbol")
    x = [len(b.keys()&p.keys())/20, churn(b, prior[0]), churn(p, prior[1])]
    x.extend((index.loc[b0, CHAR].mean() - index.loc[p6, CHAR].mean()).tolist())
    x.extend(index[["ret1","vol20"]].median().tolist())
    ret = index.long_r.fillna(0.)
    if "long_entry" in index:
        ret = ret.where(index.long_entry, 0.)
    y = 100*(ret.loc[b0].mean()-ret.loc[p6].mean())
    label_time = g.label_available_at.max()
    if "exit_at" in g:
        assert label_time >= g.exit_at.max()
    row = dict(zip(FEATURES,x))
    row.update(date=g.date.iloc[0], decision=g.decision_at.iloc[0], available=label_time, diff=y)
    return row, (b,p)


def training_data():
    key = ["date", "symbol"]
    common = ["decision_at","label_available_at","fold_cutoff","long_r",*CHAR]
    b, p = (pd.read_parquet(f,columns=[*key,*common,"score_long"]).set_index(key).sort_index() for f in (B0_OOF,P6_OOF))
    pd.testing.assert_frame_equal(b[common],p[common])
    t = b.rename(columns={"score_long":"b0"}).assign(p6=p.score_long).reset_index()
    assert t.decision_at.ge(t.fold_cutoff).all()
    data, prior = [], ({},{})
    for _,g in t.groupby("date"):
        if g.label_available_at.max() >= pd.Timestamp("2018-01-01",tz="Asia/Shanghai"):
            continue
        picks = [g[g[c].notna()].sort_values([c,"symbol"],ascending=[False,True]).symbol.head(20).tolist() for c in ("b0","p6")]
        row,prior = example(g,*picks,prior)
        data.append(row)
    assert len(data)==408
    return pd.DataFrame(data).set_index("date")


def standardized(x, med, scale):
    v = np.asarray(x,dtype=float)
    v = np.clip((np.where(np.isfinite(v), v, med)-med)/scale,-6,6)
    return np.r_[1.,v]


def train():
    f = training_data()
    lo, med, hi = np.nanpercentile(f[FEATURES],[25,50,75],axis=0)
    scale = np.maximum(hi-lo,1.e-6)
    x = np.stack([standardized(v,med,scale) for v in f[FEATURES].to_numpy()])
    y = f["diff"].to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    trend = y[0]
    for target in y[1:]:
        trend += (1-2**(-1/13))*(target-trend)
    save(OUT/"training.parquet",lambda p:f.to_parquet(p))
    dump("fit.json",dict(weeks=len(y),med=med.tolist(),scale=scale.tolist(),xx=(x.T@x).tolist(),
                         xy=(x.T@y).tolist(),mad=float(np.mean(abs(y-y.mean()))),trend=float(trend),
                         last_available=str(f.available.max())))


def calibrated_predictions(f, params):
    xx, xy = np.array(params["xx"]), np.array(params["xy"])
    med, scale = np.array(params["med"]),np.array(params["scale"])
    trend, asof = params["trend"],pd.Timestamp(params["last_available"])
    pending = []
    out = []
    penalty = np.diag([0.] + [100.]*len(FEATURES))
    count = 0
    for row in f.sort_index().itertuples():
        while pending and pending[0][0] < row.decision:
            asof, x0, diff = pending.pop(0)
            xx = (2**(-1/26))*xx + np.outer(x0,x0)
            xy = (2**(-1/26))*xy + x0*diff
            trend += (1-2**(-1/13))*(diff-trend)
            count += 1
        assert asof < row.decision < row.available
        x = standardized([getattr(row,k) for k in FEATURES],med,scale)
        out.append(dict(date=row.Index,edge=x@np.linalg.solve(xx+penalty,xy),trend=trend,
                        last_available=asof,learned_weeks=count))
        if pending:
            assert pending[-1][0] <= row.available
        pending.append((row.available,x,row.diff))
    return pd.DataFrame(out).set_index("date")


def preflight():
    upstream = json.loads((P6/"oof_manifest.json").read_text())
    old = json.loads((B0/"input_manifest.json").read_text())
    assert sha(P6_OOF)==upstream[str(P6_OOF)] and sha(B0_OOF)==old[str(B0_OOF)]
    idx = pd.date_range("2018-01-05",periods=9,freq="W-FRI")
    f = pd.DataFrame(0.,index=idx,columns=FEATURES).assign(decision=idx.tz_localize("Asia/Shanghai"),
                  available=(idx+pd.Timedelta(days=10)).tz_localize("Asia/Shanghai"),diff=np.arange(9.))
    p = dict(xx=np.eye(10).tolist(),xy=np.ones(10).tolist(),med=np.zeros(9).tolist(),scale=np.ones(9).tolist(),
             trend=0.,last_available="2017-12-25T18:00:00+08:00")
    reference = calibrated_predictions(f,p)
    f.loc[f.available.ge(f.decision.iloc[5]),"diff"] += 10000.
    pd.testing.assert_frame_equal(reference.iloc[:6],calibrated_predictions(f,p).iloc[:6])
    assert reference.learned_weeks.iloc[1]==0 and reference.learned_weeks.iloc[2]==1
    dump("ready.json",dict(no_early_label=True,initial_inputs=True))


def data_for(phase):
    import rank_risk_parent as parent
    signal = study.calendar(phase)
    frame, schedule, rosters = study.phase_inputs(phase,signal)
    other = pd.read_parquet(B0/"orders"/phase/"direct/L20.parquet")
    other = other[other.date.isin(signal.index)]
    check = ["long_entry","long_r","decision_at","exit_at","label_available_at",*CHAR]
    key = ["date","symbol"]
    pd.testing.assert_frame_equal(frame.set_index(key)[check].sort_index(),other.set_index(key)[check].sort_index())
    b0 = {d:[s for _,s in parent.pick_targets(g,20,0,1.,0.)] for d,g in other.groupby("date")}
    rows, prior = [], ({},{})
    for day,g in frame.groupby("date"):
        row, prior = example(g,b0[day],rosters[day,"long"][:20],prior)
        rows.append(row)
    return signal,frame,schedule,rosters,b0,pd.DataFrame(rows).set_index("date")


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))


def shares(arm,edge,trend,diff_cost,mad):
    net = edge-diff_cost
    if arm=="EDGE": return sigmoid(edge/mad)
    if arm=="NET": return sigmoid(net/mad)
    if arm=="SELECT": return float(net>0)
    if arm=="TREND": return sigmoid(trend/mad)
    return .75 if net>0 and trend>0 else .25


def evaluate(phase):
    sig,frame,schedule,rosters,b0,f = data_for(phase)
    training = json.loads((OUT/"fit.json").read_text())
    arms = study.phase_arms(OUT,phase,ARMS)
    if phase=="validation":
        save(OUT/"validation_examples.parquet",lambda p:f.to_parquet(p))
    else:
        prior = pd.read_parquet(OUT/"validation_examples.parquet")
        f = pd.concat([prior,f])
    predictions = calibrated_predictions(f,training).loc[sig.index]
    save(OUT/f"{phase}_predictions.csv",lambda p:predictions.to_csv(p))
    results, diagnostics = [], []
    for arm in arms:
        orders, prior_long = {}, {}
        for day, value in sig.items():
            if pd.isna(value):
                orders[day]={}
                prior_long={}
                continue
            if value<=0:
                orders[day]={(-1,s):.1 for s in rosters[day,"short"][:10]}
                prior_long={}
                continue
            p,b = equal(rosters[day,"long"][:20]),equal(b0[day])
            if arm=="BASE":
                weights=p
            else:
                diff_cost = .1*(churn(b,prior_long)-churn(p,prior_long))
                r=predictions.loc[day]
                share=shares(arm,r.edge,r.trend,diff_cost,training["mad"])
                weights={s:share*b.get(s,0.)+(1-share)*p.get(s,0.) for s in sorted(b.keys()|p.keys())}
                diagnostics.append(dict(date=day,arm=arm,b0_share=share,expected_cost_difference=diff_cost))
            orders[day]={(1,s):v for s,v in weights.items() if v>0}
            prior_long=weights
        results.append(study.ledger(OUT,phase,arm,frame,schedule,orders))
    if diagnostics:
        save(OUT/f"{phase}_shares.csv",lambda p:pd.DataFrame(diagnostics).to_csv(p,index=False))
    study.finish(OUT,phase,arms,results)


def publish(attempt):
    src=ROOT/"outputs/cross_rank_expert_v1/a001/source"
    deps=[src/"rank_risk_parent.py",src/"run_cross_rank_expert.py"]
    inputs=[P6_OOF,B0_OOF,P6/"oof_manifest.json",B0/"input_manifest.json",B0/"all_validation_locked.json",
            *[B0/"orders"/phase/"direct/L20.parquet" for phase in ("validation","test")]]
    study.publish("expert_router",attempt,Path(__file__),ROOT/"docs/research_20261202_expert_router_protocol.md",deps,inputs,
                  {"preflight":["ready.json"],"train":["fit.json","training.parquet"],"validation":["selection.json","validation_examples.parquet","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1]=="publish": publish(sys.argv[2])
        else: {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
