"""Fit expected positive and negative domestic stock returns from lagged SSE credit activity."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.nn import functional as F

import run_index_futures_curve as futures
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
CURVE = ROOT/"outputs/index_futures_curve_v1/a001"
ENDPOINT = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
FIELDS = ["rzmre","rzche","rzye","rqmcl","rqyl","rqylje","rzrqjyzl"]
BUY = ["buys","net_buy","balance"]
SELL = ["sell_volume","short_share","inventory"]
ARMS = ("FINANCE","LENDING","JOINT","CROSS")


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def decode(blob, year):
    j=json.loads(blob)
    r=j["result"]
    assert len(r)==int(j["pageHelp"]["total"]) and 150<=len(r)<=260
    frame=pd.DataFrame(r).set_index("opDate")[FIELDS].astype(float)
    frame.index=pd.to_datetime(frame.index,format="%Y%m%d")
    assert frame.index.is_unique and (frame.index.year==year).all() and np.isfinite(frame).all().all() and (frame>=0).all().all()
    np.testing.assert_allclose(frame.rzrqjyzl,frame.rzye+frame.rqylje,rtol=1e-5,atol=2)
    return frame.sort_index()


def archive(year):
    file=OUT/"raw"/f"{year}.json"
    file.parent.mkdir(exist_ok=True)
    first=str(year)+"0101"
    last=str(year)+("1031" if year==2026 else "1231")
    if not file.exists():
        params={"beginDate":first,"endDate":last,"tabType":"","stockCode":"","isPagination":"true","pageHelp.pageNo":"1",
                "pageHelp.pageSize":"500","pageHelp.beginPage":"1","pageHelp.endPage":"5","pageHelp.cacheSize":"1"}
        for retry in range(4):
            try:
                r=requests.get(ENDPOINT,params=params,headers={"Referer":"https://www.sse.com.cn/","User-Agent":"Mozilla/5.0"},timeout=25)
                r.raise_for_status()
                decode(r.content,year)
                save(file,lambda p:p.write_bytes(r.content))
                break
            except (requests.RequestException,ValueError,KeyError):
                if retry==3:raise
                time.sleep(2**retry)
    f=decode(file.read_bytes(),year)
    assert f.index.max()<=pd.Timestamp(last)
    return f,dict(year=year,first=first,last=last,rows=len(f),sha=sha(file))


def factors(f):
    one=pd.DataFrame(dict(buys=f.rzmre/f.rzye.shift(),net_buy=(f.rzmre-f.rzche)/f.rzye.shift(),
         balance=np.log(f.rzye.where(f.rzye>0)).diff(5),sell_volume=f.rqmcl/f.rqyl.shift().where(f.rqyl.shift()>0),
         short_share=f.rqylje/f.rzye,inventory=np.log(f.rqyl.where(f.rqyl>0)).diff(5))).replace([np.inf,-np.inf],np.nan)
    return one.join(one.rolling(5).mean().add_suffix("_5")).join((one-one.rolling(63).median()).add_suffix("_rel"))


def build():
    a=[]; inventory=[]
    for year in range(2010,2027):
        rows,meta=archive(year);a.append(rows);inventory.append(meta)
        print("SSE",year,len(rows),flush=True)
    tape=pd.concat(a).sort_index()
    assert tape.index.is_unique and tape.index.min()==pd.Timestamp("2010-03-31")
    f=factors(tape).join(pd.read_parquet(CURVE/"curve.parquet")[futures.SLOPE],how="inner")
    save(OUT/"factors.parquet",lambda p:f.to_parquet(p))
    dump("build.json",dict(endpoint=ENDPOINT,raw=inventory,raw_days=len(tape),common_days=len(f),sha=sha(OUT/"factors.parquet")))


def columns(arm):
    names=BUY if arm=="FINANCE" else SELL if arm=="LENDING" else BUY+SELL
    return [n+s for s in ("","_5","_rel") for n in names]+(futures.SLOPE if arm=="CROSS" else [])


def fit(x,y,path,steps):
    torch.manual_seed(42)
    model=nn.Linear(x.shape[1],2)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    start=0
    if path.exists():
        cp=torch.load(path,weights_only=True)
        model.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for step in range(start+1,steps+1):
        loss=F.mse_loss(F.softplus(model(x)),y)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==steps:
            save(path,lambda p:torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),step=step,loss=loss.item()),p))
    return model


def preflight():
    d=pd.bdate_range("2012-01-01",periods=90)
    f=pd.DataFrame({k:np.linspace(10,20,90) for k in FIELDS},index=d)
    f["rzche"]=.5*f.rzmre
    g=factors(f)
    np.testing.assert_allclose(g.net_buy.iloc[-1],10/f.rzye.iloc[-2])
    _,lag=futures.available(d,g)
    np.testing.assert_array_equal(lag.dropna().to_numpy(),d[:-1].to_numpy())
    y=torch.linspace(-5,5,15)
    truth=torch.column_stack([y.clamp_min(0),(-y).clamp_min(0)])
    torch.testing.assert_close(truth[:,0]-truth[:,1],y)
    x=torch.ones(15,4);a=fit(x,truth,OUT/"smoke.pt",9);path=OUT/"restart.pt"
    fit(x,truth,path,3);b=fit(x,truth,path,9)
    assert all(torch.equal(i,j) for i,j in zip(a.parameters(),b.parameters()))
    dump("ready.json",dict(lag=True,stock_flow_units=True,partial_moments=True,restart=True))


def source():
    assert sha(OUT/"factors.parquet")==json.loads((OUT/"build.json").read_text())["sha"]
    return pd.read_parquet(OUT/"factors.parquet")


def train():
    data=source()
    prices=pd.read_parquet(futures.DAILY,columns=["date","symbol","open","volume"],filters=[
        ("date",">=",data.index.min()),("date","<=",pd.Timestamp("2017-12-31"))])
    op=prices.pivot(index="date",columns="symbol",values="open");vol=prices.pivot(index="date",columns="symbol",values="volume")
    op=op.where((op>0)&(vol>0))
    r=(op.shift(-6)/op.shift(-1)-1).where(vol>0)
    y=100*r.mean(1).where(r.count(1)>=30)
    f,lag=futures.available(y.index,data)
    use=f.notna().all(axis=1)&y.notna()
    assert use.sum()>1400 and not use.iloc[-6:].any() and (lag[use].to_numpy()<y.index[use].to_numpy()).all()
    target=y[use].to_numpy()
    target=torch.tensor(np.column_stack([np.maximum(target,0),np.maximum(-target,0)]),dtype=torch.float32)
    models={}
    for a in ARMS:
        cols=columns(a);inputs=f.loc[use,cols]
        lo,med,hi=np.percentile(inputs,[25,50,75],axis=0)
        scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
        path=OUT/(a+".pt");fit(futures.design(inputs,scale),target,path,200)
        models[a]=dict(columns=cols,scale=scale,sha=sha(path))
    dump("fit.json",dict(models=models,samples=int(use.sum()),first=str(y.index[use][0].date()),last=str(y.index[use][-1].date()),
         last_exit=str(y.index[np.flatnonzero(use)[-1]+6].date()),build=sha(OUT/"build.json")))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms}; trace=[]
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        state=json.loads((OUT/"fit.json").read_text());assert state["build"]==sha(OUT/"build.json")
        obs=pd.read_parquet(futures.DAILY,columns=["date","volume"],filters=[("date",">=",signal.index[0]-pd.Timedelta(days=20)),("date","<=",signal.index[-1])])
        v=obs.groupby("date").volume.sum(); dates=v[v>0].index
        idx=dates.get_indexer(signal.index,method="pad"); assert (idx>=0).all()
        f,asof=futures.available(dates[idx],source())
        assert (asof.to_numpy()<dates[idx].to_numpy()).all() and f.notna().all().all()
        pf=json.loads((futures.PARENT/"fit.json").read_text());prob=pf["heads"]["PROB"]["prior"]
        slopes=np.average(pf["slopes"],axis=0,weights=[1-prob,prob])
        ranks=prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),signal.index)
        residual=pd.Series(ranks.to_numpy()@slopes,index=ranks.index)
        present=set(residual.index.get_level_values(0));borrow=frame.groupby("date").borrow_days.first()*.0835/365
        for a in arms[1:]:
            m=state["models"][a];path=OUT/(a+".pt");assert sha(path)==m["sha"]
            x=futures.design(f[m["columns"]],m["scale"]);net=nn.Linear(x.shape[1],2)
            net.load_state_dict(torch.load(path,weights_only=True)["net"])
            with torch.no_grad():pm=F.softplus(net(x)).numpy()/100
            for i,d in enumerate(signal.index):
                r=residual.xs(d) if d in present else pd.Series(dtype=float)
                ls,ss=experts[d,"long"],experts[d,"short"]
                market=pm[i,0]-pm[i,1]
                l=(len(ls)*market+r.reindex(ls).fillna(0).sum())/20
                s=-(len(ss)*(market+borrow[d])+r.reindex(ss).fillna(0).sum())/10
                orders[a][d]={(1,n):1/20 for n in ls} if l>=s else {(-1,n):1/10 for n in ss}
                trace.append(dict(date=d,arm=a,source=asof.iloc[i],spot=dates[idx[i]],up=pm[i,0],down=pm[i,1],long=l,short=s))
    save(OUT/f"{phase}_forecasts.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish(attempt):
    src=CURVE/"source"
    files=[futures.DAILY,CURVE/"curve.parquet",CURVE/"complete.json",futures.PARENT/"fit.json",prior.M6,
           *(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
           *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    deps=[src/n for n in ("run_index_futures_curve.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("margin_flows",attempt,Path(__file__),ROOT/"docs/research_20261203_margin_flows_protocol.md",deps,files,
                  {"preflight":["ready.json"],"build":["build.json","factors.parquet"],
                   "train":["fit.json",*(a+".pt" for a in ARMS)],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="index_futures_curve_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
