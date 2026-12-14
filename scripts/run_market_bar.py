"""Matched tests of published market candles, industry indices, and realized A-share breadth."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

import market_bar_inputs as inputs
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
OOF = ROOT / "outputs/exposure_vintage_v1/a001"
OLD = "market_ret1 market_ret4 market_ret12 market_vol20 breadth activity".split()
ARMS = ("BASE","OLD6","BAR30","BOTH","IND","WIDE","ALL")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def preflight():
    src=json.loads((inputs.RAW/"sources.json").read_text())
    for s in src["files"]:
        assert sha(inputs.RAW/(s["code"]+".json"))==s["sha256"]
    assert len(src["files"])==11
    assert sha(OOF/"oof_training.parquet")==json.loads((OOF/"complete.json").read_text())["hashes"]["oof_training.parquet"]
    r=inputs.read_index(inputs.MARKET); c=inputs.weekly_candle(r)
    assert len(c.columns)==30 and np.isfinite(c.loc["2017-12-15"]).all()
    dump("ready.json",dict(index_files=len(src["files"]),columns=list(c)))


def context(old):
    added=pd.read_parquet(OUT/"context.parquet")
    # Holidays have no new index bar. A missing field on a real row is never forward-filled.
    extra=added.reindex(old.index,method="ffill",tolerance=pd.Timedelta(days=14))
    return old[OLD].join(extra)


def families(f):
    bar=[c for c in f if c.startswith("bar_")]
    sector=[c for c in f if c.startswith("sector_")]
    wide=[c for c in f if c.startswith("wide_")]
    assert len(bar)==30 and len(sector)==len(wide)==4
    return dict(OLD6=OLD,BAR30=bar,BOTH=OLD+bar,IND=OLD+bar+sector,WIDE=OLD+bar+wide,ALL=OLD+bar+sector+wide)


def scale(x,med,iqr):
    return np.clip((x-med)/iqr,-5,5)


def probability(f,params):
    x=scale(f[params["names"]].to_numpy(float),np.array(params["med"]),np.array(params["iqr"]))
    return 1/(1+np.exp(-(x@np.array(params["coef"])+params["bias"])))


def train():
    t=pd.read_parquet(OOF/"oof_training.parquet").set_index("date").sort_index()
    assert len(t)==408 and t.index.max()<pd.Timestamp("2018-01-01")
    f=context(t).dropna()
    assert len(f)>260 and f.index.is_unique
    y=t.loc[f.index,"long"].gt(t.loc[f.index,"short"]).astype(int)
    all_params={}
    for arm,names in families(f).items():
        x=f[names].to_numpy(float)
        lo,med,hi=np.percentile(x,[25,50,75],axis=0)
        iqr=np.where(hi-lo>1.e-8,hi-lo,1.)
        z=scale(x,med,iqr)
        model=LogisticRegression(C=.1,solver="lbfgs",max_iter=1000,tol=1.e-9).fit(z,y)
        assert model.n_iter_[0] < 1000
        s=np.linalg.svd(z-z.mean(0),compute_uv=False)**2
        params=dict(names=names,med=med.tolist(),iqr=iqr.tolist(),coef=model.coef_[0].tolist(),
                    bias=float(model.intercept_[0]),effective_rank=float(s.sum()**2/(s@s)))
        prob=probability(f,params)
        np.testing.assert_allclose(prob,model.predict_proba(z)[:,1],atol=1.e-13,rtol=0)
        params["cut"]=np.quantile(prob,[.2,.8]).tolist()
        all_params[arm]=params
    dump("fit.json",dict(weeks=len(f),first=str(f.index.min().date()),last=str(f.index.max().date()),models=all_params))


def leg_label(frame,schedule,rosters,signal):
    market_days=schedule.set_index("date")
    y={}
    for day,g in frame[frame.date.isin(signal.dropna().index)].groupby("date"):
        g=g.set_index("symbol"); legs=[]
        for side,n,sgn in (("long",20,1),("short",10,-1)):
            names=rosters[(day,side)][:n]
            assert len(names)==n
            rows=g.loc[names]; fill=rows[side+"_entry"].astype(bool)
            value=sgn*rows.loc[fill,side+"_r"].fillna(0.).sum()/n
            if side=="short":
                days=(market_days.at[day,"exit_at"]-market_days.at[day,"entry_at"]).total_seconds()/86400
                value-=fill.mean()*.0835*days/365
            legs.append(value)
        y[day]=int(legs[0]>legs[1])
    return pd.Series(y)


def evaluate(phase):
    signal=study.calendar(phase)
    frame,schedule,rosters=study.phase_inputs(phase,signal)
    folder="validation" if phase=="validation" else "history"
    old=pd.read_csv(DATA/folder/"market_features.csv",parse_dates=["date"]).set_index("date").loc[signal.index]
    f=context(old)
    assert f.index.equals(signal.index) and np.isfinite(f.loc[signal.notna()]).all().all()
    arms=study.phase_arms(OUT,phase,ARMS)
    models=json.loads((OUT/"fit.json").read_text())["models"]
    y=leg_label(frame,schedule,rosters,signal) if len(arms)>1 else None
    scores=[]; results=[]
    for arm in arms:
        taper=pd.Series(False,index=f.index)
        if arm!="BASE":
            model=models[arm];lo,hi=model["cut"]
            p=pd.Series(probability(f,model),index=f.index)
            taper=((p.lt(lo)&signal.gt(0))|(p.gt(hi)&signal.le(0)))&signal.notna()
            s=p.loc[y.index]
            scores.append(dict(arm=arm,weeks=len(y),auc=roc_auc_score(y,s),brier=brier_score_loss(y,s),
                               accuracy=accuracy_score(y,s.gt(.5)),changed=int(taper.sum())))
        orders={}
        for day,v in signal.items():
            orders[day]={}
            if pd.isna(v): continue
            side,n,sgn=("long",20,1) if v>0 else ("short",10,-1)
            w=(.5 if taper.at[day] else 1.)/n
            orders[day]={(sgn,name):w for name in rosters[(day,side)][:n]}
        results.append(study.ledger(OUT,phase,arm,frame,schedule,orders))
    if scores:
        save(OUT/f"{phase}_prediction.csv",lambda p:pd.DataFrame(scores).to_csv(p,index=False))
    study.finish(OUT,phase,arms,results)


def publish(attempt):
    dep=ROOT/"outputs/residual_path_v1/a001/source"
    deps=[dep/"rank_risk_parent.py",dep/"run_cross_rank_expert.py",Path(inputs.__file__),
          ROOT/"scripts/prepare_hierarchy_580_mon.py"]
    files=[inputs.MANIFEST,inputs.RAW/"sources.json",OOF/"complete.json",OOF/"oof_training.parquet",
           ROOT/"src/quant_mvp/data.py",ROOT/"src/quant_mvp/hierarchy_data.py",
           *(DATA/s/"market_features.csv" for s in ("validation","history"))]
    files.extend(inputs.RAW/(c+".json") for c in (inputs.MARKET,*inputs.SECTORS))
    study.publish("market_bar",attempt,Path(__file__),ROOT/"docs/research_20261202_market_bar_protocol.md",
                  deps,files,{"preflight":["ready.json"],"build":["context.parquet","industry_bars.parquet","coverage.csv"],
                              "train":["fit.json"],"validation":["selection.json","validation_metrics.csv","validation_prediction.csv"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite="exposure_vintage_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"fetch":inputs.fetch,"preflight":preflight,"build":lambda:inputs.build(OUT),"train":train,
          "validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
