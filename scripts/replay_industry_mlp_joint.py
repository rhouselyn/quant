"""Compare an identical industry MLP under MSE and Gaussian contrast losses."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import yaml

from replay_industry_mlp import pooled
from replay_industry_allocation import (
    CATALOG, RISK, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy, publish,
    replay, score_members, score_pair, snapshot, tilt,
)


def fit(rows, cutoff, groups, loss_rows, hidden=16):
    assert rows.date.nunique()>=40 and rows.mature_at.lt(cutoff).all()
    then = rows.groupby("date").date.transform("size")
    weights=(1/then).to_numpy()
    features=np.stack(rows.embedding)
    scaler=StandardScaler().fit(features,sample_weight=weights)
    y=rows.outcome.to_numpy()
    scale=max(float(np.sqrt(np.average(y**2,weights=weights))),1e-6)
    locations=rows.pivot(index="date",columns="group",values="outcome").reindex(columns=groups)/scale
    residual=locations.sub(locations.mean().fillna(0.)).fillna(0.).to_numpy()
    cov=residual.T@residual/len(residual)
    cov=.5*cov+.5*np.diag(np.diag(cov))+np.eye(len(groups))*.01
    blocks=list(rows.groupby("date"))
    width=max(len(g) for _,g in blocks)
    x=np.zeros((len(blocks),width,features.shape[1]))
    y=np.zeros((len(blocks),width))
    budget=np.zeros_like(y)
    valid=np.zeros_like(y,dtype=bool)
    precision=np.zeros((len(blocks),width,width))
    for i,(_,g) in enumerate(blocks):
        n=len(g)
        q=g.q0.to_numpy()
        assert n>=2 and np.isclose(q.sum(),1) and abs(q@g.outcome)<1e-9
        x[i,:n]=scaler.transform(np.stack(g.embedding))
        y[i,:n]=g.outcome.to_numpy()/scale
        budget[i,:n]=q
        valid[i,:n]=True
        idx=np.searchsorted(groups,g.group)
        H=helmert(n)
        sub=H@cov[np.ix_(idx,idx)]@H.T
        P=H.T@np.linalg.solve(sub,H)/(n-1)
        assert np.linalg.eigvalsh(sub).min()>0 and np.max(abs(P@np.ones(n)))<1e-9
        precision[i,:n,:n]=P
    # A common constant rescales the Gaussian gradient without changing its optimum.
    normalizer = np.trace(precision,axis1=1,axis2=2).mean()
    xt,yt,qt,mt,pt=[torch.tensor(a,dtype=torch.float32) for a in (x,y,budget,valid,precision/normalizer)]
    models={}
    for arm in ("mse","joint"):
        torch.manual_seed(42)
        model=nn.Sequential(nn.Linear(features.shape[1],hidden),nn.GELU(),nn.Linear(hidden,1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        for epoch in range(1,13):
            for idx in torch.randperm(len(xt)).split(16):
                p=model(xt[idx]).squeeze(-1)
                error=(p-(p*qt[idx]).sum(-1,keepdim=True)-yt[idx])*mt[idx]
                loss=((error.square().sum(-1)/mt[idx].sum(-1)) if arm=="mse" else
                      torch.einsum("bi,bij,bj->b",error,pt[idx],error)).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                p=model(xt).squeeze(-1)
                e=(p-(p*qt).sum(-1,keepdim=True)-yt)*mt
                train_mse=float((e.square().sum(-1)/mt.sum(-1)).mean())*scale**2
                train_quad=float(torch.einsum("bi,bij,bj->b",e,pt,e).mean())
            loss_rows.append(dict(cutoff=cutoff,arm=arm,epoch=epoch,weeks=len(blocks),
                                  train_mse=train_mse,train_joint_quad=train_quad))
        assert model[-1].weight.count_nonzero()>0
        models[arm]=model.eval()
    return scaler,scale,models


def main(out, hidden=16):
    val,hist=[STANDARD/"snapshots"/s for s in ("validation","history")]
    phases=("validation","test")
    manifests=[snapshot(d) for d in (val,hist)]
    proxies=[phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
             for d,m,p in zip((val,hist),manifests,phases)]
    r=next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec=[Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_=score_members([(*spec,r)],*manifests,TAPE,proxies[0][2])
    lock,scores=next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3]
    run=spec[0]
    cfg=yaml.safe_load((run/"config.yaml").read_text(encoding="utf-8"))
    risk=pd.read_parquet(RISK,columns=["date","symbol","ewma"]).set_index(["date","symbol"]).ewma
    archive=pd.read_parquet(ROOT/"outputs/industry_mlp_v1/report/weekly.parquet")
    train,final=None,None
    loss_rows,forecasts,weekly,table,diffs=[],[],[],[],[]
    for phase,directory,(frame,schedule,_) in zip(phases,(val,hist),proxies):
        dates=pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source=score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows,intended,universe=pooled(directory,run,cfg,source)
        groups=np.sort(universe.unique())
        allocations=pd.DataFrame(
            [(day,g,float(q)) for day,keys in intended.items()
             for g,q in (universe.loc[[s for _,s in keys]].value_counts()/20).items()],
            columns=["date","group","q0"])
        rows=rows.merge(allocations,on=["date","group"],validate="one_to_one")
        if phase=="validation":
            train=rows.dropna(subset=["outcome","mature_at"])
        trained,fit_at,targets=None,-13,{}
        for i,(day,g) in enumerate(rows.groupby("date")):
            g=g.set_index("group")
            cutoff=g.decision_at.iloc[0]
            matured=train.loc[train.mature_at.lt(cutoff)]
            if i-fit_at>=13 and (phase=="validation" or trained is None) and matured.date.nunique()>=40:
                trained=fit(matured,cutoff,groups,loss_rows,hidden)
                fit_at=i
            signals=pd.DataFrame(np.nan,index=g.index,columns=["mse","joint"])
            if trained is not None:
                scaler,scale,models=trained
                x=torch.tensor(scaler.transform(np.stack(g.embedding)),dtype=torch.float32)
                with torch.no_grad():
                    for arm,model in models.items():
                        raw=scale*model(x).squeeze(-1).numpy()
                        signals[arm]=raw-g.q0@raw
            forecasts.append(signals.assign(phase=phase,date=day,outcome=g.outcome).reset_index())
            names=[s for _,s in intended[day]]
            sector=universe.loc[names]
            risk_g=risk.loc[day].reindex(names).groupby(sector).agg(lambda v:v.mean(skipna=False))
            q0=g.q0
            anchor=tilt(q0,-np.log(risk_g.where(risk_g.gt(0))),1.)
            weights={"risk":anchor,**{k:tilt(anchor,signals[k],.02) for k in signals}}
            targets[day]={}
            for arm,q in weights.items():
                delta=q-q0
                q=q0+delta*min(1.,.05/max(delta.abs().max(),1e-12))
                targets[day][arm]={key:w*q[sector[key[1]]]/q0[sector[key[1]]] for key,w in intended[day].items()}
        if phase=="test":
            final=trained
        for fee in (10,30):
            books={}
            for arm in ("b0","risk","mse","joint"):
                book,events=replay(source,dates,SPEC,cost_bps=fee,reweight=None if arm=="b0" else
                                   lambda day,_:targets[day][arm])
                filled=events[["date","symbol"]].assign(filled=events.filled.gt(0))
                if arm in ("b0","risk"):
                    old=archive.query("phase==@phase and arm==@arm and trade_bps==@fee")
                    np.testing.assert_allclose(book.net,old.set_index("date").loc[dates].net,atol=1e-12,rtol=0)
                if arm=="b0":
                    base=filled
                else:
                    pd.testing.assert_frame_equal(filled,base)
                case=dict(phase=phase,trade_bps=fee,arm=arm)
                weekly.append(book.assign(**case))
                table.append(dict(**case,**metrics(book)))
                for ctrl in books:
                    diffs.append(dict(**case,control=ctrl,**paired(book.net.to_numpy(),books[ctrl].net.to_numpy())))
                books[arm]=book
        print(f"{phase}: {len(dates)} weeks replayed",flush=True)
    assert final is not None

    def save(stage):
        for k,data in [("metrics",table),("paired",diffs),("losses",loss_rows)]:
            pd.DataFrame(data).to_csv(stage/f"{k}.csv",index=False)
        pd.concat(weekly,ignore_index=True).to_parquet(stage/"weekly.parquet",index=False)
        pd.concat(forecasts,ignore_index=True).to_parquet(stage/"forecasts.parquet",index=False)
        scaler,scale,models=final
        torch.save(dict(heads={k:m.state_dict() for k,m in models.items()},scale=scale,
                        center=torch.tensor(scaler.mean_),std=torch.tensor(scaler.scale_)),stage/"heads.pt")
    publish(out,save)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--width",type=int,choices=(16,64),default=16)
    args=parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        main(args.out.resolve(),args.width)
