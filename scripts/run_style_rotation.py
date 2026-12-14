"""Forecast the payoffs to size, turnover and overnight stock characteristics."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

import weekly_policy_study as study
from run_cross_rank_expert import save, sha
from run_exposure_vintage import train_net, transform

ROOT=study.ROOT
OUT=Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/dataset_v2"
TRAIN=DATA/"snapshots/BQ_F0_r2"
RAW=ROOT/"data/akshare_580_daily/daily_raw/daily.parquet"
ATTRS=["small","cold","night"]
ARMS=("BASE","SMALL","COLD","MOM13","LEARNED","PICK")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def weekly_raw(daily):
    valid=daily.volume.gt(0)&daily.close.gt(0)&daily.outstanding_share.gt(0)&daily.turnover.gt(0)
    df=daily[valid].sort_values(["symbol","date"]).copy()
    assert not df.duplicated(["symbol","date"]).any()
    np.testing.assert_allclose(df.volume/df.outstanding_share,df.turnover,rtol=1e-8,atol=1e-10)
    df["week"]=df.date.dt.to_period("W-FRI").dt.end_time.dt.normalize()
    assert df.week.ge(df.date).all()
    df["small"]=-np.log(df.close*df.outstanding_share)
    return df.groupby(["week","symbol"],sort=True).agg(small=("small","last"),turn=("turnover","mean")).rename_axis(["date","symbol"])


def panels(directory,last_day):
    daily=pd.read_parquet(RAW,columns=["date","symbol","volume","close","outstanding_share","turnover"],filters=[("date","<=",pd.Timestamp(last_day))])
    raw=weekly_raw(daily);del daily
    weekly=pd.read_parquet(directory/"weekly.parquet",columns=["date","symbol","observed","ret1","d_on","d_in"],filters=[("date","<=",pd.Timestamp(last_day))]).set_index(["date","symbol"]).sort_index()
    assert weekly.index.is_unique and raw.index.is_unique
    df=weekly.join(raw,validate="one_to_one")
    turn=df.turn.unstack().rolling(4,min_periods=2).mean()
    night=(df.d_on-df.d_in).where(df.observed).unstack().rolling(4,min_periods=2).mean()
    df["cold"]=-turn.stack();df["night"]=night.stack()
    attrs=df[ATTRS].where(df.observed & df.turn.notna(),axis=0)
    ranks=(2*attrs.groupby(level="date").rank(pct=True)-1)
    weekly_ret=np.expm1(df.ret1.where(df.observed)).unstack()
    past={}
    for k in ATTRS:
        yesterday=ranks[k].unstack().shift(1)
        high=weekly_ret.where(yesterday>1/3);low=weekly_ret.where(yesterday< -1/3)
        past[k]=((high.mean(axis=1)-low.mean(axis=1))*100).where((high.count(axis=1)>=5)&(low.count(axis=1)>=5))
    past=pd.DataFrame(past)
    moments={f"{k}_mean_{n}":past[k].rolling(n,min_periods=n).mean() for k in ATTRS for n in (1,4,13,26)}
    moments.update({f"{k}_sd":past[k].rolling(13,min_periods=13).std() for k in ATTRS})
    market=pd.read_csv(directory/"market_features.csv",parse_dates=["date"]).set_index("date")
    return ranks,pd.DataFrame(moments).join(market,validate="one_to_one")


def arch():
    return nn.Sequential(nn.Linear(21,16),nn.GELU(),nn.Linear(16,3))


def allocate(roster,side,attrs,style,mode):
    sign,n=(1,20) if side=="long" else (-1,10)
    names=roster[:2*n if mode=="PICK" else n]
    if mode=="BASE":
        return {(sign,s):1/n for s in names}
    characteristics=attrs.reindex(names).fillna(0)
    if mode in ("SMALL","COLD"):
        strength=sign*characteristics[mode.lower()]
    else:
        strength=sign*characteristics.mul(style,axis=1).mean(axis=1)
    if mode=="PICK":
        base=np.arange(len(names))/max(len(names)-1,1)
        expert=(strength.rank(ascending=False,method="average")-1)/max(len(names)-1,1)
        frame=pd.DataFrame(dict(symbol=names,score=.65*base+.35*expert.to_numpy()))
        names=frame.sort_values(["score","symbol"]).symbol.head(n).tolist();weights=np.ones(len(names))/n
    else:
        weights=(1+.5*strength.to_numpy(float))
        weights=weights/weights.sum()*(len(names)/n)
    assert np.isfinite(weights).all() and (weights>0).all() and abs(weights.sum()-len(names)/n)<1e-12
    return {(sign,s):float(w) for s,w in zip(names,weights)}


def preflight():
    src=json.loads((TRAIN/"manifest.json").read_text())["sources"]
    assert src[str(RAW)]==sha(RAW)
    days=pd.bdate_range("2015-01-05",periods=12)
    simple=pd.DataFrame(dict(date=days,symbol="x",volume=10.,close=np.arange(12)+1.,outstanding_share=100.,turnover=.1))
    prior=weekly_raw(simple.iloc[:5])
    full=weekly_raw(simple)
    pd.testing.assert_frame_equal(prior,full.loc[prior.index])
    roster=[f"s{i:02d}" for i in range(40)]
    attrs=pd.DataFrame(np.linspace(-1,1,40)[:,None]*np.ones((1,3)),index=roster,columns=ATTRS)
    for arm in ARMS: allocate(roster,"long",attrs,np.ones(3),arm)
    a=allocate(roster,"short",attrs,np.ones(3),"SMALL")
    assert a[-1,"s00"]>a[-1,"s09"]
    torch.manual_seed(5);x=torch.randn(19,21);y=torch.randn(19,3)
    m=train_net(x,y,OUT/"smoke_full.pt",14,arch)
    path=OUT/"smoke_resume.pt";train_net(x,y,path,10,arch);r=train_net(x,y,path,14,arch)
    assert all(torch.equal(v,r.state_dict()[k]) for k,v in m.state_dict().items())
    dump("ready.json",dict(raw_hash=sha(RAW),prefix_and_recovery=True))


def train():
    label=pd.read_parquet(TRAIN/"labels.parquet")
    valid=label.valid & label.decision_at.lt(label.entry_at)&label.entry_at.lt(label.exit_at)&label.label_available_at.ge(label.exit_at)&label.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")) & np.isfinite(label.ret)
    known=label[valid].set_index(["date","symbol"])
    ranks,features=panels(TRAIN,known.index.get_level_values("date").max())
    ret=np.expm1(known.ret).reindex(ranks.index)
    spreads={}
    for c in ATTRS:
        high=ret.where(ranks[c]>1/3).groupby(level="date")
        low=ret.where(ranks[c]< -1/3).groupby(level="date")
        spreads[c]=((high.mean()-low.mean())*100).where((high.count()>=5)&(low.count()>=5))
    labels=pd.DataFrame(spreads).dropna()
    f=features.loc[labels.index]
    q1,med,q3=np.nanpercentile(f,[25,50,75],axis=0);scale=np.maximum(q3-q1,1e-6)
    x=transform(f,med,scale);y=labels.to_numpy("float32")
    assert x.shape==(len(y),21) and len(y)>800 and np.isfinite(x).all()
    ridge=Ridge(alpha=100).fit(x,y)
    train_net(torch.from_numpy(x),torch.from_numpy(y),OUT/"net.pt",120,arch)
    save(OUT/"training.parquet",lambda p:f.join(labels).reset_index().to_parquet(p,index=False))
    dump("fit.json",dict(weeks=len(f),first=str(f.index.min()),last=str(f.index.max()),med=med.tolist(),scale=scale.tolist(),
         coef=ridge.coef_.tolist(),intercept=ridge.intercept_.tolist(),features=list(f.columns),net_sha=sha(OUT/"net.pt")))


def evaluate(phase):
    sig=study.calendar(phase)
    frame,schedule,rosters=study.phase_inputs(phase,sig)
    arms=study.phase_arms(OUT,phase,ARMS)
    attrs=mom=pred=None
    if len(arms)>1:
        directory=DATA/"standard_v1/snapshots"/("validation" if phase=="validation" else "history")
        ranks,f=panels(directory,sig.index.max())
        attrs={d:g.droplevel("date") for d,g in ranks.loc[ranks.index.get_level_values("date").isin(sig.index)].groupby(level="date")}
        f=f.loc[sig.index]
        fit=json.loads((OUT/"fit.json").read_text())
        assert list(f.columns)==fit["features"] and sha(OUT/"net.pt")==fit["net_sha"]
        x=transform(f,np.array(fit["med"]),np.array(fit["scale"]))
        m=arch();m.load_state_dict(torch.load(OUT/"net.pt",weights_only=True)["state"])
        with torch.no_grad():
            yhat=(m(torch.from_numpy(x)).numpy()+x@np.array(fit["coef"]).T+np.array(fit["intercept"]))/2
        pred=pd.DataFrame(np.sign(yhat),index=sig.index,columns=ATTRS)
        mom=np.sign(f[[f"{k}_mean_13" for k in ATTRS]].fillna(0)).set_axis(ATTRS,axis=1)
        save(OUT/f"{phase}_style_signals.csv",lambda p:pd.DataFrame(yhat,index=sig.index,columns=ATTRS).to_csv(p))
    results=[]
    for arm in arms:
        orders={}
        for day,logit in sig.items():
            if pd.isna(logit):
                orders[day]={};continue
            side="long" if logit>0 else "short"
            directions=(mom if arm=="MOM13" else pred)
            orders[day]=allocate(rosters[day,side],side,None if attrs is None else attrs[day],
                                 None if directions is None else directions.loc[day],arm)
        results.append(study.ledger(OUT,phase,arm,frame,schedule,orders))
    study.finish(OUT,phase,arms,results)


def publish(attempt):
    protocol=ROOT/"docs/research_20261202_style_rotation_protocol.md"
    prior=ROOT/"outputs/cross_rank_expert_v1/a001/source"
    dependencies=[prior/"run_cross_rank_expert.py",prior/"rank_risk_parent.py",ROOT/"scripts/run_exposure_vintage.py"]
    inputs=[RAW,TRAIN/"labels.parquet"]
    for directory in (TRAIN,DATA/"standard_v1/snapshots/validation",DATA/"standard_v1/snapshots/history"):
        inputs.extend(directory/item for item in ("weekly.parquet","market_features.csv","manifest.json"))
    study.publish("style_rotation",attempt,Path(__file__),protocol,dependencies,inputs,{
                  "preflight":["ready.json"],"train":["fit.json","net.pt","training.parquet"],
                  "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]})


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
