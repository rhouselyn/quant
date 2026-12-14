"""Learn one asset-basket return function from individual or summed observations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

import single_p6_returns as p

OUT=Path(__file__).resolve().parents[1]
FIRST=p.ROOT/"outputs/single_p6_returns_v1/a001"
ARMS=[(loss,kernel) for loss in ("levels","sum") for kernel in ("linear","relu")]


def underlying(phase):
    p.OUT=OUT if phase=="history" else FIRST
    return p.rows(phase)


def baskets(names,x,amount,eligible):
    # x is normalized P6 vector, predicted simple return, and six market components.
    score=x[:,-7]
    g=pd.DataFrame(dict(symbol=names,score_long=score,score_short=score,amount=amount,short_ok=eligible))
    index=pd.Index(names)
    result=[]
    for spec in [(20,0,1.,0.),(0,10,0.,1.)]:
        chosen=[s for _,s in p.pick_targets(g,*spec)]
        if len(chosen):
            portfolio=x[index.get_indexer(chosen),:-6].mean(axis=0)
            state=np.r_[portfolio,x[:,:-6].mean(axis=0),x[0,-6:]]
        else: state=None
        result.append((chosen,state))
    return result


def kernel(x,z,kind):
    cross=(x@z.T)/x.shape[1]
    if kind=="linear": return cross
    norm=np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(z,axis=1))/x.shape[1]
    cos=np.divide(cross,norm,out=np.zeros_like(cross),where=norm>0).clip(-1,1)
    return norm*(np.sqrt(np.maximum(0,1-cos*cos))+(np.pi-np.arccos(cos))*cos)/np.pi


def observation_cov(k,loss):
    return k if loss=="levels" else k.reshape(len(k)//2,2,len(k)//2,2).sum(axis=(1,3))


def basis(x,y,loss,kind):
    mu,sd=x.mean(axis=0),x.std(axis=0)
    sd[sd<1e-8]=1.
    z=(x-mu)/sd
    k=observation_cov(kernel(z,z,kind),loss)
    vals,vecs=eigh(k,check_finite=True)
    scale=float(np.diag(k).mean())
    center=float(y.mean())
    target=(y-center) if loss=="levels" else (y-center).reshape(-1,2).sum(axis=1)
    return dict(mu=mu,sd=sd,z=z,center=center), (np.maximum(vals,0),vecs,vecs.T@target,scale)


def coefficients(system,loss,rate):
    vals,vecs,target,scale=system
    coef=vecs@(target/(vals+rate*scale))
    return coef if loss=="levels" else np.repeat(coef,2)


def design():
    raw=p.directory("train")
    amounts=pd.read_parquet(raw/"weekly.parquet",columns=[*p.KEY,"amount"]).set_index(p.KEY,verify_integrity=True).amount
    labels=pd.read_parquet(raw/"labels.parquet",columns=[*p.KEY,"ret","label_available_at","exit_at","valid"])
    known=labels.valid & np.isfinite(labels.ret) & (labels.exit_at<=labels.label_available_at) & (labels.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    labels=labels.loc[known].set_index(p.KEY,verify_integrity=True)
    dates,maturity,states,target,counts=[],[],[],[],[]
    for day,names,_,x in underlying("train"):
        if day not in labels.index.levels[0]: continue
        pair=baskets(names,x,amounts.loc[day].reindex(names).to_numpy(),np.ones(len(names),bool))
        daily=labels.loc[day]
        realized=[daily.reindex(selected).dropna(subset=["ret"]) for selected,_ in pair]
        if not all(len(frame) for frame in realized): continue
        dates.append(day)
        maturity.append(max(frame.label_available_at.max() for frame in realized))
        states.extend(v for _,v in pair)
        target.extend(np.expm1(frame.ret).mean() for frame in realized)
        counts.append([len(frame) for frame in realized])
    early=np.repeat(pd.DatetimeIndex(maturity)<pd.Timestamp("2014",tz="Asia/Shanghai"),2)
    late=np.repeat(pd.DatetimeIndex(dates)>=pd.Timestamp("2014"),2)
    return np.asarray(states),np.asarray(target),early,late,np.array(counts)


def fit():
    x,y,early,late,counts=design()
    assert np.isfinite(x).all() and np.isfinite(y).all() and not (early&late).any()
    fitted={}
    for loss,kind in ARMS:
        stat,system=basis(x[early],y[early],loss,kind)
        cross=kernel((x[late]-stat["mu"])/stat["sd"],stat["z"],kind)
        trials=[]
        for rate in (.001,.01,.1,1.):
            residual=stat["center"]+cross@coefficients(system,loss,rate)-y[late]
            err=residual if loss=="levels" else residual.reshape(-1,2).sum(axis=1)
            trials.append((float(np.mean(err**2)),-rate))
        error,neg=min(trials)
        stat,system=basis(x,y,loss,kind)
        path=OUT/(loss+"_"+kind+".npz")
        p.save(path,lambda tmp:np.savez(tmp,**stat,coef=coefficients(system,loss,-neg)))
        fitted[path.stem]=dict(rate=-neg,inner_mse=error,sha=p.sha(path))
    p.note(OUT/"fit.json",dict(weeks=len(y)//2,early_weeks=int(early.sum()//2),late_weeks=int(late.sum()//2),
                              realized_stock_counts=counts.sum(axis=0).tolist(),models=fitted))


def read_models(arms):
    fitted=p.read(OUT/"fit.json")["models"]
    models={}
    for arm in arms:
        path=OUT/(arm+".npz")
        assert p.sha(path)==fitted[arm]["sha"]
        with np.load(path,allow_pickle=False) as values: models[arm]=dict(values)
    return models


def decide(legs,mu,days):
    fee,borrow=p.FEES[0]
    weights=[len(legs[i][0])/n for i,n in enumerate((20,10))]
    utilities=[0., weights[0]*(mu[0]-fee/10000),
               weights[1]*(-mu[1]-fee/10000-borrow*days/365)]
    side=int(np.argmax(utilities))
    if side==0: return {}
    n,sign=[(20,1),(10,-1)][side-1]
    return {(sign,s):1/n for s in legs[side-1][0]}


def evaluate(phase):
    p.OUT=OUT
    arms=["_".join(pair) for pair in ARMS] if phase=="validation" else p.history_gate()
    if not arms:
        p.note(OUT/"complete.json",dict(history="withheld",passed=[]))
        return
    models=read_models(arms)
    raw=p.directory(phase);tape=p.DATA/"replay_inputs_full"
    frame,cal,_=p.phase_proxy(raw,p.read(raw/"manifest.json"),tape/"raw_open.parquet",tape/"eligibility.parquet",phase=phase)
    start,end=p.phase_days(phase);cal=cal.loc[(cal.date>=start)&(cal.date<end)]
    assert len(cal)==(153 if phase=="validation" else 295)
    frame=frame.loc[frame.date.isin(cal.date)]
    known=frame.set_index(p.KEY)[["amount","short_ok","borrow_days"]]
    orders={arm:{} for arm in arms}
    forecasts=[]
    for day,names,_,x in underlying(phase):
        if day not in known.index.levels[0]:continue
        g=known.loc[day].reindex(names)
        assert g.short_ok.notna().all()
        legs=baskets(names,x,g.amount.to_numpy(),g.short_ok.to_numpy())
        for arm,model in models.items():
            values=[]
            for _,state in legs:
                if state is None: value=0.
                else:
                    cross=kernel(((state-model["mu"])/model["sd"])[None,:],model["z"],arm.split("_")[1])
                    value=float(model["center"]+(cross@model["coef"])[0])
                values.append(value)
            assert np.isfinite(values).all()
            orders[arm][day]=decide(legs,values,g.borrow_days.iloc[0])
            forecasts.append(dict(date=day,arm=arm,long_mu=values[0],short_asset_mu=values[1],
                                  long_size=len(legs[0][0]),short_size=len(legs[1][0])))
    refs=p.read(OUT/"reference.json")[phase]
    metrics,ledgers,events,passed=[],[],[],[]
    for arm in arms:
        assert set(orders[arm])==set(cal.date)
        good=True
        for fee,borrow in p.FEES:
            w,e=p.replay(frame,cal.date,(20,10,0.,0.),fee,borrow,target_picker=lambda g,*_:orders[arm][g.date.iloc[0]])
            w=w.merge(cal[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
            v=p.independently_calculated(w);r=refs[str(fee)];bps=float(w.net.mean()*10000)
            flag=v["cagr"]>=r[0] and bps>=r[1] and v["max_drawdown"]<=r[2]
            metrics.append(dict(arm=arm,fee=fee,cagr=v["cagr"],mean_bps=bps,max_drawdown=v["max_drawdown"],passed=flag,weeks=len(w)))
            good &= flag
            ledgers.append(w.assign(arm=arm,fee=fee))
            if fee==10 and len(e):events.append(e.assign(arm=arm))
        if good:passed.append(arm)
    file=OUT/(phase+"_metrics.csv")
    p.save(file,lambda tmp:pd.DataFrame(metrics).to_csv(tmp,index=False))
    p.save(OUT/(phase+"_forecasts.parquet"),lambda tmp:pd.DataFrame(forecasts).to_parquet(tmp,index=False))
    p.save(OUT/(phase+"_weeks.parquet"),lambda tmp:pd.concat(ledgers).to_parquet(tmp,index=False))
    p.save(OUT/(phase+"_orders.parquet"),lambda tmp:(pd.concat(events) if events else pd.DataFrame()).to_parquet(tmp,index=False))
    p.note(OUT/("validation_lock.json" if phase=="validation" else "complete.json"),dict(passed=passed,metrics_sha=p.sha(file)))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


def preflight():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(12,7));y=rng.normal(size=12)
    for loss,kind in ARMS:
        stat,system=basis(x,y,loss,kind)
        mat=kernel(stat["z"],stat["z"],kind)
        a=np.eye(len(y)) if loss=="levels" else np.kron(np.eye(len(y)//2),np.ones((1,2)))
        k=a@mat@a.T
        exact=a.T@np.linalg.solve(k+np.eye(len(k))*.1*np.diag(k).mean(),a@(y-y.mean()))
        np.testing.assert_allclose(coefficients(system,loss,.1),exact,atol=1e-10)
    p.note(OUT/"preflight.json",dict(passed=True))


if __name__=="__main__":
    action=sys.argv[1]
    if action=="preflight":preflight()
    elif action=="fit":fit()
    elif action=="encode_history":
        p.OUT=OUT
        p.export("history")
    elif action in ("validation","history"):evaluate(action)
    else:raise ValueError(action)
