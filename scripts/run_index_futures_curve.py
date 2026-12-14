"""Learn cash-equity payoffs from lagged CFFEX contract curves and positioning."""
import csv
import io
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.nn import functional as F

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
PARENT=ROOT/"outputs/side_experts_v1/a001"
MODES=("SLOPE","FLOW","BOTH")
HEADER=["合约代码","今结算","今收盘","成交量","持仓量"]
SLOPE=["near_next","near_far","bend","close_settle"]
FLOW=["volume_share","interest_share","volume_interest","interest_change"]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def curve(records):
    r=sorted(records)
    if len(r)<3:return None
    month,settle,close,vol,oi=r[0]
    def slope(row):
        return 12*np.log(row[1]/settle)/(row[0]-month)
    total_v=sum(x[3] for x in r);total_i=sum(x[4] for x in r)
    if total_i<=0 or close<=0:return None
    near,far=slope(r[1]),slope(r[-1])
    return dict(near_next=near,near_far=far,bend=near-far,close_settle=np.log(close/settle),
                volume_share=vol/total_v,interest_share=oi/total_i,volume_interest=np.log(total_v/total_i),total_interest=total_i)


def parse(content,month):
    result=[]
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        assert archive.testzip() is None
        files=[n for n in archive.namelist() if re.fullmatch(month+r"\d{2}_1\.csv",Path(n).name,re.I)]
        assert len(files)>=5,(month,archive.namelist()[:5])
        for name in sorted(files):
            raw=archive.read(name)
            try: data=raw.decode("utf-8-sig")
            except UnicodeDecodeError: data=raw.decode("gb18030")
            reader=csv.reader(io.StringIO(data));header=[c.strip() for c in next(reader)]
            indices=[header.index(c) for c in HEADER];items=[]
            for row in reader:
                if not row:continue
                contract=row[indices[0]].strip()
                if not re.fullmatch(r"IF\d{4}",contract):continue
                prices=[pd.to_numeric(row[j].strip().replace(",",""),errors="coerce") for j in indices[1:]]
                if not np.isfinite(prices).all() or prices[0]<=0 or prices[2]<=0 or prices[3]<0:continue
                m=int(contract[2:4])*12+int(contract[4:])
                items.append((m,*prices))
            assert len(items)==len({v[0] for v in items})
            row=curve(items)
            if row:result.append(dict(date=pd.to_datetime(Path(name).name[:8],format="%Y%m%d"),**row))
    assert result,month
    return result,len(files)


def month_archive(month):
    directory=OUT/"raw";directory.mkdir(exist_ok=True)
    path=directory/(month+".zip")
    url=f"http://www.cffex.com.cn/sj/historysj/{month}/zip/{month}.zip"
    if path.exists():
        rows,days=parse(path.read_bytes(),month)
    else:
        for i in range(4):
            try:
                r=requests.get(url,timeout=(10,35));r.raise_for_status()
                rows,days=parse(r.content,month)
                save(path,lambda p:p.write_bytes(r.content))
                break
            except (requests.RequestException,zipfile.BadZipFile):
                if i==3:raise
                time.sleep(1+i)
    return rows,dict(month=month,url=url,sha=sha(path),files=days,usable=len(rows),first=str(rows[0]["date"].date()),last=str(rows[-1]["date"].date()))


def build():
    months=pd.period_range("2010-04","2026-10",freq="M").strftime("%Y%m").tolist()
    rows=[];meta=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for values,source in pool.map(month_archive,months):
            rows.extend(values);meta.append(source)
            if len(meta)%12==0:print("archives",len(meta),source["month"],flush=True)
    f=pd.DataFrame(rows).set_index("date").sort_index()
    assert f.index.is_unique and len(meta)==len(months)
    f["interest_change"]=np.log(f.total_interest).diff(5)
    f=f[SLOPE+FLOW];f=f.join(f.rolling(5).mean().add_suffix("_avg"))
    save(OUT/"curve.parquet",lambda p:f.to_parquet(p))
    dump("build.json",dict(months=meta,days=len(f),curve=sha(OUT/"curve.parquet")))


def available(dates,features):
    i=features.index.searchsorted(dates,side="left")-1
    chosen=features.iloc[np.maximum(i,0)].copy();src=chosen.index
    chosen.index=dates
    good=(i>=0)&((dates-src).days<=14)
    chosen.loc[~good,:]=np.nan
    return chosen,pd.Series(src,index=dates).where(good)


def fit(x,y,path,steps):
    torch.manual_seed(42);net=nn.Linear(x.shape[1],1);opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01)
    start=0
    if path.exists():
        cp=torch.load(path,weights_only=True);net.load_state_dict(cp["net"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for step in range(start+1,steps+1):
        loss=F.huber_loss(net(x).squeeze(-1),y,delta=2.)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==steps:save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=step,loss=loss.item()),p))
    return net


def preflight():
    # Absolute settlement levels can move together without changing the annualized slope.
    c=curve([(251,100,100,10,10),(252,101,101,5,6),(255,104,104,5,4)])
    assert np.isclose(c["near_next"],12*np.log(1.01)) and np.isclose(c["interest_share"],.5)
    assert (21*12+1)-(20*12+12)==1
    ix=pd.to_datetime(["2018-01-05","2018-01-08","2018-01-09"]);f=pd.DataFrame(dict(x=[1,2,3]),index=ix)
    aligned,dates=available(ix,f);assert np.isnan(aligned.x.iloc[0]) and aligned.x.iloc[1]==1 and dates.iloc[-1]==ix[-2]
    x=torch.ones((13,3));y=torch.ones(13);a=fit(x,y,OUT/"smoke.pt",9);pth=OUT/"restart.pt"
    fit(x,y,pth,3);b=fit(x,y,pth,9)
    assert all(torch.equal(i,j) for i,j in zip(a.parameters(),b.parameters()))
    dump("ready.json",dict(curve_identity=True,strict_lag=True,resume=True))


def design(f,scale):
    z=np.nan_to_num(np.clip((f.to_numpy()-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.column_stack([z,np.maximum(z,0)]),dtype=torch.float32)


def frozen_curve():
    meta=json.loads((OUT/"build.json").read_text());assert sha(OUT/"curve.parquet")==meta["curve"]
    return pd.read_parquet(OUT/"curve.parquet")


def train():
    source=frozen_curve()
    raw=pd.read_parquet(DAILY,columns=["date","symbol","open","volume"],filters=[
        ("date",">=",source.index.min()),("date","<=",pd.Timestamp("2017-12-31"))])
    op=raw.pivot(index="date",columns="symbol",values="open")
    vol=raw.pivot(index="date",columns="symbol",values="volume")
    op=op.where((op>0)&(vol>0))
    r=(op.shift(-6)/op.shift(-1)-1).where(vol>0);y=100*r.mean(axis=1).where(r.count(axis=1)>=30)
    f,asof=available(y.index,source);use=y.notna()&f.notna().all(axis=1)
    assert use.sum()>1500 and not use.iloc[-6:].any() and (asof[use].to_numpy()<f.index[use].to_numpy()).all()
    models={}
    for mode in MODES:
        fields=SLOPE if mode=="SLOPE" else (FLOW if mode=="FLOW" else SLOPE+FLOW)
        cols=fields+[c+"_avg" for c in fields];data=f.loc[use,cols]
        lo,med,hi=np.percentile(data,[25,50,75],axis=0)
        scale=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
        path=OUT/(mode+".pt");fit(design(data,scale),torch.tensor(y[use].to_numpy(),dtype=torch.float32),path,200)
        models[mode]=dict(columns=cols,scale=scale,sha=sha(path))
    dump("fit.json",dict(models=models,build=sha(OUT/"build.json"),samples=int(use.sum()),first=str(y.index[use][0]),
                         last=str(y.index[use][-1]),exit=str(y.index[np.flatnonzero(use)[-1]+6])))


def evaluate(phase):
    signal=study.calendar(phase);arms=["BASE",*MODES] if phase=="validation" else study.phase_arms(OUT,phase,MODES)
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms};trace=[]
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,s):1/cap for s in p6.get((d,side),[])[:cap]}
    if len(arms)>1:
        fit_state=json.loads((OUT/"fit.json").read_text());assert fit_state["build"]==sha(OUT/"build.json")
        dates=pd.read_parquet(DAILY,columns=["date","volume"],filters=[("date",">=",signal.index[0]-pd.Timedelta(days=20)),
            ("date","<=",signal.index[-1])]).groupby("date").volume.sum()
        sessions=dates[dates>0].index
        idx=sessions.get_indexer(signal.index,method="pad");assert min(idx)>=0
        f,asof=available(sessions[idx],frozen_curve())
        assert (asof.to_numpy()<sessions[idx].to_numpy()).all() and f.notna().all().all()
        pf=json.loads((PARENT/"fit.json").read_text());p=pf["heads"]["PROB"]["prior"]
        ranks=prior.stock_ranks(prior.STANDARD/("validation" if phase=="validation" else "history"),signal.index)
        slopes=np.average(pf["slopes"],axis=0,weights=[1-p,p]);res=pd.Series(ranks.to_numpy()@slopes,index=ranks.index)
        covered=set(res.index.get_level_values(0).unique());interest=frame.groupby("date").borrow_days.first()*.0835/365
        for a in arms[1:]:
            item=fit_state["models"][a];weights=OUT/(a+".pt");assert sha(weights)==item["sha"]
            x=design(f[item["columns"]],item["scale"]);net=nn.Linear(x.shape[1],1)
            net.load_state_dict(torch.load(weights,weights_only=True)["net"])
            with torch.no_grad():forecast=net(x).squeeze(-1).numpy()/100
            for i,d in enumerate(signal.index):
                v=res.xs(d) if d in covered else pd.Series(dtype=float);ls,ss=experts[d,"long"],experts[d,"short"]
                l=(len(ls)*forecast[i]+v.reindex(ls).fillna(0).sum())/20
                s=-(len(ss)*(forecast[i]+interest[d])+v.reindex(ss).fillna(0).sum())/10
                orders[a][d]={(1,n):1/20 for n in ls} if l>=s else {(-1,n):1/10 for n in ss}
                trace.append(dict(date=d,source=asof.iloc[i],spot_date=sessions[idx[i]],arm=a,market=forecast[i],long=l,short=s))
    save(OUT/f"{phase}_forecasts.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    replay=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,replay,prior.gate,prior.gate)


def publish(attempt):
    src=PARENT/"source";files=[DAILY,PARENT/"fit.json",prior.M6,*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
                              *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("index_futures_curve",attempt,Path(__file__),ROOT/"docs/research_20261203_index_futures_curve_protocol.md",
                  [src/n for n in ("run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],
                  files,{"preflight":["ready.json"],"build":["curve.parquet","build.json"],
                         "train":["fit.json",*(k+".pt" for k in MODES)],"validation":["selection.json","validation_metrics.csv"],
                         "history":["complete.json","test_metrics.csv"]},prerequisite="side_experts_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
