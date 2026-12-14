"""Evaluate within-week industry rankings from the published industry candle factors."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import market_bar_inputs as inputs
import weekly_policy_study as study
from run_cross_rank_expert import FEATURES, save

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/market_bar_v1/a001"
ARMS = ("MOM5","RET2","IND30","INTERACT")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def data():
    features=pd.read_parquet(PARENT/"industry_bars.parquet")
    features=features[features.date.lt("2021")].set_index(["date","code"]).sort_index()
    y=[]; market=inputs.read_index(inputs.MARKET).loc[:"2021-01-15"]
    weeks=market.index.to_period("W-FRI").end_time.normalize()
    starts=pd.Series(market.index,index=weeks).groupby(level=0).min()
    for code in inputs.SECTORS:
        tape=inputs.read_index(code).open.reindex(starts.to_numpy())
        tape.index=starts.index
        y.append((tape.shift(-2)/tape.shift(-1)-1).rename("next_return").to_frame().assign(code=code))
    targets=pd.concat(y).rename_axis("date").reset_index().set_index(["date","code"])
    known=features.notna().all(axis=1).groupby(level="date").sum().eq(10)
    x=features[features.index.get_level_values("date").isin(known[known].index)]
    assert x.groupby(level="date").size().eq(10).all()
    returns=targets.reindex(x.index).next_return
    assert returns.notna().all()
    by=x.groupby(level="date")
    raw=by.rank(pct=True)-.55
    target=returns.groupby(level="date").rank(pct=True)-.55
    dates=x.index.get_level_values("date")
    context=pd.read_parquet(PARENT/"context.parquet")[["bar_ret5","bar_vol20"]].reindex(dates)
    assert np.isfinite(context).all().all()
    return raw,context.to_numpy(),target,returns,dates,starts.shift(-2).reindex(dates)


def design(arm,x,m):
    if arm=="RET2":return x[["ret1","ret5"]].to_numpy()
    z=x[FEATURES].to_numpy()
    return z if arm=="IND30" else np.column_stack([z,z*m[:,0,None],z*m[:,1,None]])


def preflight():
    x,_,_,_,_,_=data()
    shifted=x.ret5+np.sin(np.arange(len(x))//10)
    pd.testing.assert_series_equal(x.ret5.groupby(level=0).rank(),shifted.groupby(level=0).rank())
    dump("ready.json",dict(identical_common_shift_ranks=True))


def train():
    x,m,y,_,dates,exits=data()
    use=(exits<pd.Timestamp("2018-01-01")).to_numpy()
    lo,med,hi=np.percentile(m[use],[25,50,75],axis=0)
    iqr=hi-lo;assert min(iqr)>0
    m=np.clip((m-med)/iqr,-3,3)
    fits={}
    for arm in ARMS[1:]:
        z=design(arm,x,m)
        model=Ridge(alpha=100,fit_intercept=False,solver="svd").fit(z[use],y.to_numpy()[use])
        fits[arm]=model.coef_.tolist()
    dump("fit.json",dict(weeks=dates[use].nunique(),rows=int(use.sum()),last=str(dates[use].max().date()),
                         med=med.tolist(),iqr=iqr.tolist(),coef=fits))


def validate():
    x,m,_,r,dates,_=data()
    params=json.loads((OUT/"fit.json").read_text())
    m=np.clip((m-np.array(params["med"]))/np.array(params["iqr"]),-3,3)
    calendar=study.calendar("validation").index
    use=dates.isin(calendar)
    rows=[]
    for arm in ARMS:
        score=x.ret5.to_numpy() if arm=="MOM5" else design(arm,x,m) @ np.array(params["coef"][arm])
        t=r.loc[use].to_frame("ret").assign(score=score[use])
        for day,g in t.groupby(level=0):
            order=g.sort_values("score",kind="stable").ret
            rows.append(dict(date=day,arm=arm,ic=g.score.corr(g.ret,method="spearman"),
                             spread=order.iloc[-3:].mean()-order.iloc[:3].mean()))
    t=pd.DataFrame(rows)
    assert t.ic.notna().all()
    save(OUT/"weekly.csv",lambda p:t.to_csv(p,index=False))
    periods={"all":t,"2018-19":t[t.date.dt.year<2020],"2020":t[t.date.dt.year==2020]}
    summary=[]
    for period,g in periods.items():
        for arm,s in g.groupby("arm"):
            summary.append(dict(period=period,arm=arm,weeks=len(s),ic=s.ic.mean(),spread_bps=s.spread.mean()*1.e4))
    save(OUT/"summary.csv",lambda p:pd.DataFrame(summary).to_csv(p,index=False))
    ic=t.pivot(index="date",columns="arm",values="ic")
    n=len(ic);rng=np.random.default_rng(42);starts=rng.integers(0,n-7,size=(5000,int(np.ceil(n/8))))
    indices=(starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
    ci={}
    for a,b in (("IND30","RET2"),("INTERACT","IND30")):
        delta=(ic[a]-ic[b]).to_numpy()
        ci[a+"-"+b]=[float(delta.mean()),*np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist()]
    dump("complete.json",dict(weeks=n,scheduled=len(calendar),absent_inputs=len(calendar.difference(ic.index)),
                              excluded_missing_targets=0,paired_ic_delta=ci))


def publish(attempt):
    src=PARENT/"source"
    deps=[src/name for name in ("rank_risk_parent.py","market_bar_inputs.py","prepare_hierarchy_580_mon.py","run_cross_rank_expert.py")]
    files=[PARENT/"industry_bars.parquet",PARENT/"context.parquet",inputs.RAW/"sources.json",
           ROOT/"src/quant_mvp/hierarchy_data.py",ROOT/"src/quant_mvp/data.py"]
    files.extend(inputs.RAW/(c+".json") for c in (inputs.MARKET,*inputs.SECTORS))
    study.publish("industry_bar_probe",attempt,Path(__file__),ROOT/"docs/research_20261202_industry_bar_probe_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json"],"validation":["weekly.csv","summary.csv","complete.json"]},
                  prerequisite="market_bar_a001_build")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":validate}[sys.argv[1]]()
