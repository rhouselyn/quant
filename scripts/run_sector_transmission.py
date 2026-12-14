"""Fit a shared daily industry network and price stocks through lagged, observable exposures."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
RAW=ROOT/"outputs/market_bar_inputs_v1/sources"
DAILY=ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
CODES=[str(i) for i in range(399381,399391)]
MODES=("LOCAL","GRAPH","STUDENT")


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def quotes(code):
    raw=json.loads((RAW/(code+".json")).read_bytes())["data"]
    assert str(raw["indexCode"])==code
    f=pd.DataFrame(raw["data"],columns=raw["item"])
    f.index=pd.to_datetime(f.timestamp)
    assert f.index.is_unique
    v=f[["open","close"]].apply(pd.to_numeric).sort_index()
    return v.where(v>0)


def graph(resid):
    lead,follow=resid[:-1],resid[1:]
    a=lead-lead.mean(0);b=follow-follow.mean(0)
    weights=(a.T@b)/np.maximum(np.sqrt((a*a).sum(0)[:,None]*(b*b).sum(0)),1e-12)
    np.fill_diagonal(weights,0.)
    winners=np.argsort(-abs(weights),axis=0,kind="stable")[:3]
    sparse=np.zeros_like(weights)
    np.put_along_axis(sparse,winners,np.take_along_axis(weights,winners,axis=0),axis=0)
    return sparse/np.maximum(abs(sparse).sum(0),1e-12)


def panel(tapes,end=None):
    market=tapes["399317"].loc[:end]
    dates=market.index
    close=pd.DataFrame({k:tapes[k].close for k in CODES}).reindex(dates)
    opened=pd.DataFrame({k:tapes[k].open for k in CODES}).reindex(dates)
    index=np.log(market.close);log=np.log(close)
    r=log.diff();mr=index.diff()
    residual=r.sub(mr,axis=0).to_numpy()
    extra5=log.diff(5).sub(index.diff(5),axis=0).to_numpy()
    own=[log.diff(1),log.diff(5),log.diff(20),r.rolling(20).std(ddof=0)]
    broad=[index.diff(1),index.diff(5),index.diff(20),mr.rolling(20).std(ddof=0)]
    x=np.stack([v.to_numpy() for v in own]+[np.broadcast_to(v.to_numpy()[:,None],close.shape) for v in broad],axis=-1)
    edges=np.zeros((len(dates),10,10))
    peers=np.full((len(dates),10,2),np.nan)
    for i in range(127,len(dates)):
        obs=residual[i-126:i+1]
        if np.isfinite(obs).all():
            edges[i]=graph(obs)
            peers[i,:,0]=residual[i]@edges[i]
            peers[i,:,1]=extra5[i]@edges[i]
    y=100*(opened.shift(-6)/opened.shift(-1)-1)
    return dates,np.concatenate([x,peers],axis=-1),y.to_numpy(),edges,mr.to_numpy(),residual


def exposure(asset,mkt,industry):
    ok=np.isfinite(asset)&np.isfinite(mkt)
    if ok.sum()<63:return 1.,-1,0.
    a,b=asset[ok],mkt[ok]
    a=a-a.mean();b=b-b.mean()
    beta=float(np.clip(a@b/max(b@b,1e-12),0,2))
    resid=a-beta*b
    corrs=[];slopes=[]
    for sec in industry[ok].T:
        use=np.isfinite(sec)
        if use.sum()<63:
            corrs.append(0.);slopes.append(0.);continue
        v=sec[use]-sec[use].mean();u=resid[use]-resid[use].mean()
        cov=u@v
        corrs.append(cov/max(np.sqrt((u@u)*(v@v)),1e-12))
        slopes.append(float(np.clip(cov/max(v@v,1e-12),0,2)))
    j=int(np.argmax(corrs))
    return (beta,j,slopes[j]) if corrs[j]>0 else (beta,-1,0.)


def design(x,scale):
    z=np.nan_to_num(np.clip((x-scale["median"])/scale["iqr"],-4,4))
    return torch.tensor(np.concatenate([z,np.maximum(z,0)],axis=-1),dtype=torch.float32)


def fit(x,y,mode,path,n):
    torch.manual_seed(42)
    model=nn.Linear(x.shape[-1],2 if mode=="STUDENT" else 1)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    start=0
    if path.exists():
        cp=torch.load(path,weights_only=True)
        model.load_state_dict(cp["model"]);opt.load_state_dict(cp["opt"]);start=cp["step"]
    for step in range(start+1,n+1):
        prediction=model(x)
        error=y-prediction[...,0]
        if mode=="STUDENT":
            sigma=F.softplus(prediction[...,1])+.1
            loss=(sigma.log()+2.5*torch.log1p((error/sigma)**2/4)).mean()
        else:
            loss=F.huber_loss(prediction[...,0],y,delta=2.)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0 or step==n:
            save(path,lambda p:torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),step=step,loss=loss.item()),p))
    return model


def tapes():
    return {k:quotes(k) for k in ["399317",*CODES]}


def preflight():
    t=tapes();d,x,y,*_=panel(t,"2015-08-31");day=pd.Timestamp("2015-06-19")
    dd,xx,yy,*_=panel(t,day);i=d.get_loc(day)
    np.testing.assert_allclose(xx,x[:i+1],equal_nan=True)
    np.testing.assert_allclose(yy[:-6],y[:i-5],equal_nan=True)
    changed={k:g.copy() for k,g in t.items()}
    for g in changed.values():g.loc[g.index>day,:]*=1.8
    np.testing.assert_allclose(panel(changed,"2015-08-31")[1][:i+1],xx,equal_nan=True)
    rng=np.random.default_rng(42);v=rng.normal(size=(127,10));v[1:,2]=v[:-1,5]
    assert np.argmax(abs(graph(v)[:,2]))==5
    market=rng.normal(size=126);sector=rng.normal(size=(126,10))
    norm=market-market.mean();sector-=np.outer(norm,norm@sector/(norm@norm))
    b,j,c=exposure(.8*market+.6*sector[:,2],market,sector)
    np.testing.assert_allclose([b,j,c],[.8,2,.6],atol=1e-10)
    a=torch.ones((20,3));y=torch.ones(20)
    for k in MODES:
        full=fit(a,y,k,OUT/(k+"_smoke.pt"),9);part=OUT/(k+"_restart.pt")
        fit(a,y,k,part,3);resumed=fit(a,y,k,part,9)
        assert all(torch.equal(p,q) for p,q in zip(full.parameters(),resumed.parameters()))
    dump("ready.json",dict(prefix=True,known_leading_industry=True,stock_exposure=True,resume=True))


def train():
    d,x,y,*_=panel(tapes(),"2017-12-31")
    ok=np.isfinite(x).all(axis=(1,2))&np.isfinite(y).all(axis=1)
    assert np.isnan(y[-6:]).all() and ok.sum()>1000
    values=x[ok];target=torch.tensor(y[ok],dtype=torch.float32)
    models={}
    for mode in MODES:
        sub=values[...,:8] if mode=="LOCAL" else values
        lo,med,hi=np.percentile(sub.reshape(-1,sub.shape[-1]),[25,50,75],axis=0)
        s=dict(median=med.tolist(),iqr=np.maximum(hi-lo,1e-8).tolist())
        path=OUT/(mode+".pt");fit(design(sub,s),target,mode,path,200)
        models[mode]=dict(scale=s,sha=sha(path))
    dump("fit.json",dict(models=models,dates=int(ok.sum()),rows=int(ok.sum()*10),first=str(d[ok][0]),last=str(d[ok][-1]),
                         last_exit=str(d[np.flatnonzero(ok)[-1]+6])))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*MODES] if phase=="validation" else study.phase_arms(OUT,phase,MODES)
    frame,schedule,p6,experts=prior.baskets(phase,signal)
    orders={a:{} for a in arms};logs=[];links=[]
    for day,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][day]={} if pd.isna(z) else {(sgn,n):1/cap for n in p6.get((day,side),[])[:cap]}
    if len(arms)>1:
        dates,x,_,edges,mkt,ir=panel(tapes(),signal.index[-1])
        ii=dates.get_indexer(signal.index,method="ffill")
        assert np.min(ii)>=126 and (dates[ii]<=signal.index).all()
        models=json.loads((OUT/"fit.json").read_text())["models"];pred={}
        for mode in arms[1:]:
            path=OUT/(mode+".pt");assert sha(path)==models[mode]["sha"]
            f=design(x[ii,:,:8] if mode=="LOCAL" else x[ii],models[mode]["scale"])
            model=nn.Linear(f.shape[-1],2 if mode=="STUDENT" else 1)
            model.load_state_dict(torch.load(path,weights_only=True)["model"])
            with torch.no_grad():pred[mode]=model(f)[...,0].numpy()/100
        raw=pd.read_parquet(DAILY,columns=["date","symbol","close","volume"],filters=[
            ("date",">=",dates[ii[0]-127]),("date","<=",dates[ii[-1]])])
        raw["close"]=raw.close.where(raw.volume.gt(0)&raw.close.gt(0))
        ret=np.log(raw.pivot(index="date",columns="symbol",values="close").reindex(dates)).diff()
        days=frame.groupby("date").borrow_days.first()
        for k,(day,i) in enumerate(zip(signal.index,ii)):
            books=[experts[day,"long"],experts[day,"short"]]
            coeff={}
            sl=slice(i-125,i+1)
            for stock in sorted(set(books[0])|set(books[1])):
                b,j,c=exposure(ret[stock].to_numpy()[sl],mkt[sl],ir[sl])
                coeff[stock]=(b,j,c)
                logs.append(dict(date=day,stock=stock,market_beta=b,industry=CODES[j] if j>=0 else "",industry_beta=c))
            for u,v in zip(*np.nonzero(edges[i])):
                links.append(dict(date=day,leader=CODES[u],follower=CODES[v],weight=edges[i,u,v]))
            for mode in arms[1:]:
                forecast=pred[mode][k];common=float(forecast.mean())
                tilt=forecast-common
                values={s:b*common+(c*tilt[j] if j>=0 else 0.) for s,(b,j,c) in coeff.items()}
                l=sum(values[s] for s in books[0])/20
                h=-(sum(values[s] for s in books[1])+days[day]*.0835/365*len(books[1]))/10
                orders[mode][day]=({(1,s):1/20 for s in books[0]} if l>=h else {(-1,s):1/10 for s in books[1]})
    for name,v in (("exposures",logs),("edges",links)):
        save(OUT/f"{phase}_{name}.parquet",lambda p:pd.DataFrame(v).to_parquet(p,index=False))
    replay=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,replay,prior.gate,prior.gate)


def publish(attempt):
    src=ROOT/"outputs/side_experts_v1/a001/source"
    files=[DAILY,RAW/"sources.json",*(RAW/(k+".json") for k in ["399317",*CODES]),prior.M6,
           *(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test"))]
    study.publish("sector_transmission",attempt,Path(__file__),ROOT/"docs/research_20261203_sector_transmission_protocol.md",
                  [src/n for n in ("run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")],files,
                  {"preflight":["ready.json"],"train":["fit.json",*(k+".pt" for k in MODES)],"validation":["selection.json","validation_metrics.csv"],
                   "history":["complete.json","test_metrics.csv"]},prerequisite="side_experts_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
