"""Fit time-varying industry covariance and replay cost-aware B0 allocation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from replay_industry_attention import fit, panel
from replay_industry_allocation import (
    CATALOG, ROOT, SPEC, STANDARD, TAPE, metrics, paired, phase_proxy, pick_targets,
    publish, replay, score_members, score_pair, snapshot,
)
from kit_transfer_data import load_source


class JointRisk(nn.Module):
    def __init__(self, cov, width=16):
        super().__init__()
        eig, vectors = np.linalg.eigh(cov)
        loadings = vectors[:,-3:] * np.sqrt(eig[-3:] * .75)
        self.loadings = nn.Parameter(torch.from_numpy(loadings.astype(np.float32)))
        scale = np.sqrt(np.maximum(np.diag(cov)-np.sum(loadings**2,axis=1),.005**2))
        self.register_buffer("scale",torch.from_numpy(scale.astype(np.float32)))
        self.diagonal = nn.Linear(width,1)
        self.bias = nn.Parameter(torch.zeros(len(cov)))
        nn.init.zeros_(self.diagonal.weight)
        nn.init.zeros_(self.diagonal.bias)

    def forward(self, features):
        s = .003 + self.scale * torch.exp(.8*torch.tanh(self.diagonal(features).squeeze(-1)+self.bias))
        return self.loadings @ self.loadings.T + torch.diag_embed(s.square())


def mvn_nll(error, cov, mask):
    block = torch.where(mask.unsqueeze(-1)&mask.unsqueeze(-2),cov,0.)
    chol = torch.linalg.cholesky(block+torch.diag_embed((~mask).to(cov.dtype)))
    e = torch.where(mask,error,0.).unsqueeze(-1)
    white = torch.linalg.solve_triangular(chol,e,upper=False)
    logdet = 2*chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    return .5*(white.square().sum((-1,-2))+logdet+mask.sum(-1)*np.log(2*np.pi))


def dynamic_forecasts(val,hist,p):
    meta = json.loads((p/"fit.json").read_text())
    width = meta.get("width",16)
    dates,x,available,y,maturity,universe = panel(hist)
    rd,rx,ra,ry,rm,ru = panel(val)
    pd.testing.assert_series_equal(ru,universe)
    pd.testing.assert_index_equal(rd,dates[:len(rd)])
    np.testing.assert_array_equal(rx,x[:len(rd)])
    np.testing.assert_array_equal(ra,available[:len(ra)])
    cutoff = pd.Timestamp("2018-01-01",tz="Asia/Shanghai")
    pre = rd < cutoff.tz_localize(None)
    np.testing.assert_array_equal(ry[pre],y[:len(rd)][pre])
    assert rm[pre].equals(maturity.iloc[:len(rd)][pre])
    stop = dates.searchsorted(cutoff.tz_localize(None))-5
    train = np.flatnonzero((np.arange(len(dates))<stop)&(maturity<cutoff)&
                           (np.isfinite(y)&available[:,:-1]).any(1))
    cal = train[-200:]
    oof = []
    for fold in np.split(cal,2):
        deadline = dates[fold[0]].tz_localize("Asia/Shanghai")
        prefix = train[(train<fold[0]-5)&(maturity.iloc[train]<deadline).to_numpy()]
        means,_ = fit(x,available,y,prefix,fold,width=width)
        oof.append(means["attention"])
    evaluate = np.flatnonzero(dates>=cutoff.tz_localize(None))
    state = {}
    means,fixed = fit(x,available,y,train,evaluate,capture=state,width=width)
    archived = np.load(p/"forecast.npz")
    np.testing.assert_array_equal(archived["dates"],dates[evaluate].to_numpy())
    np.testing.assert_allclose(archived["attention"],means["attention"],atol=1e-6,rtol=0)
    np.testing.assert_allclose(archived["covariance"],fixed,atol=1e-12,rtol=0)
    shrink = meta["shrinkage"]["attention"]
    with torch.no_grad():
        h = torch.cat([state["model"].tokens(torch.from_numpy(state["inputs"][idx]),
                         torch.from_numpy(available[idx]))[:,:-1] for idx in np.array_split(np.r_[cal,evaluate],20)])
    mask = torch.from_numpy(np.isfinite(y[cal])&available[cal,:-1])
    e = torch.from_numpy(np.nan_to_num(y[cal]-np.concatenate(oof)).astype(np.float32))
    head = JointRisk(fixed,width)
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    losses = []
    torch.manual_seed(42)
    for epoch in range(1,13):
        for idx in torch.randperm(len(cal)).split(32):
            loss = mvn_nll(e[idx],head(h[idx]),mask[idx]).mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            losses.append(dict(epoch=epoch,train_nll=float(mvn_nll(e,head(h[:len(cal)]),mask).mean())))
    with torch.no_grad():
        dynamic = head(h[len(cal):]).numpy()
    assert np.linalg.eigvalsh(dynamic).min()>0 and np.max(np.abs(dynamic[0]-dynamic[1]))>1e-9
    print(f"attention reproduced; covariance fitted on {len(cal)} chronologically cross-fitted weeks",flush=True)
    return dates[evaluate],np.sort(universe.unique()),means,fixed,dynamic,y[evaluate],available[evaluate,:-1],shrink,head,losses


def optimize(q0, U, prior, signal, cov, fee):
    """Solve the convex quadratic objective with epigraph variables for turnover."""
    g,n = len(q0),len(prior)
    c = fee/1e4
    cov = (cov+cov.T)*.5
    assert np.linalg.eigvalsh(cov).min()>-1e-9
    cap = np.minimum(q0+.05,np.sum(U>0,axis=0)*.10)
    low = np.maximum(q0-.05,q0*.2)
    A = np.block([[U,-np.eye(n)],[-U,-np.eye(n)]])
    constraints = [LinearConstraint(np.r_[np.ones(g),np.zeros(n)],1.,1.),
                   LinearConstraint(A,-np.inf,np.r_[prior,-prior])]
    def objective(z):
        q,t = z[:g],z[g:]
        d = q-q0
        return 1000*(2*q@cov@q + .025*(d@d) - signal@d + c*t.sum())
    def jac(z):
        q = z[:g]
        return 1000*np.r_[4*cov@q + .05*(q-q0)-signal,np.full(n,c)]
    initial = np.r_[q0,np.abs(U@q0-prior)]
    solution = minimize(objective,initial,jac=jac,method="SLSQP",constraints=constraints,
                        bounds=list(zip(low,cap))+[(0.,None)]*n,
                        options=dict(ftol=1e-10,maxiter=200))
    if not solution.success:
        raise ValueError(solution.message)
    q = solution.x[:g]
    assert np.isclose(q.sum(),1,atol=1e-9,rtol=0) and (q>=low-1e-9).all() and (q<=cap+1e-9).all()
    assert objective(solution.x)<=objective(initial)+1e-7
    return q


def risk_bridge(history,B,U,dynamic_cov):
    # Both group baskets come from a single PSD stock covariance estimate.
    E = U-B
    D = np.column_stack([B,E])
    centered = history-history.mean(0)
    e = centered@D
    variance = np.maximum(centered.var(0,ddof=1),1e-6)
    C = .5*np.cov(e,rowvar=False) + .5*D.T@(variance[:,None]*D)
    g = B.shape[1]
    yy, ey, ee = C[:g,:g],C[g:,:g],C[g:,g:]
    m = np.linalg.solve(yy,ey.T).T
    xi = ee-m@yy@m.T
    I = np.eye(g)
    fixed = yy+ey+ey.T+ee
    dynamic = (I+m)@dynamic_cov@(I+m).T+xi
    np.testing.assert_allclose(fixed,(I+m)@yy@(I+m).T+xi,atol=1e-10)
    return fixed,dynamic


def main(out, forecast_dir=None, fit_dynamic=False):
    np.testing.assert_allclose(optimize(np.array([.5,.5]),np.repeat(np.eye(2)/10,10,axis=0),np.full(20,.05),
                                      np.array([.002,0.]),np.eye(2)*.001,30),[.5,.5],atol=1e-8)
    val,hist=[STANDARD/"snapshots"/p for p in ("validation","history")]
    custom=forecast_dir is not None
    forecast_dir=forecast_dir or ROOT/"outputs/industry_attention_v1/report"
    if not custom or fit_dynamic:
        dates,groups,means,fixed,dynamic,y,available,shrink,head,losses = dynamic_forecasts(val,hist,forecast_dir)
    else:
        with np.load(forecast_dir/"forecast.npz") as saved:
            dates=pd.DatetimeIndex(saved["dates"])
            groups,fixed,available=[saved[k] for k in ("groups","covariance","available")]
            means={k:saved[k] for k in ("base","attention")}
        shrink=json.loads((forecast_dir/"fit.json").read_text())["shrinkage"]["attention"]
        dynamic=None
    fixed_mean = np.expm1(means["attention"]+np.diag(fixed)/2)
    signal = shrink*(fixed_mean-np.expm1(means["base"]+np.diag(fixed)/2))
    nlls={}
    if dynamic is not None:
        dynamic_diag = np.diagonal(dynamic,axis1=1,axis2=2)
        dynamic_loc = means["attention"] + .5*(np.diag(fixed)-dynamic_diag)
        np.testing.assert_allclose(fixed_mean,np.expm1(dynamic_loc+dynamic_diag/2),atol=1e-12)
        dynamic_simple = (1+fixed_mean)[:,:,None]*(1+fixed_mean)[:,None,:]*np.expm1(dynamic)
        mask = torch.from_numpy(np.isfinite(y)&available)
        for arm,loc,C in [("fixed",means["attention"],fixed),("dynamic",dynamic_loc,dynamic)]:
            nlls[arm]=mvn_nll(torch.from_numpy(y-loc),torch.from_numpy(C.astype(float)),mask).numpy()
    daily,calendar,symbols,_ = load_source()
    close = daily.pivot(index="date",columns="symbol",values="close").reindex(index=calendar,columns=symbols)
    opening = daily.pivot(index="date",columns="symbol",values="open").reindex_like(close)
    daily_returns = np.log(close).diff()
    del daily
    universe = pd.read_csv(hist/"universe.csv").set_index("symbol").loc[symbols,"industry_id"]
    observed = pd.read_parquet(hist/"weekly.parquet",columns=["date","symbol","observed"])
    observed = observed.loc[observed.observed].groupby("date").symbol.agg(set)
    sessions = pd.read_parquet(hist/"sessions.parquet").set_index("date")
    phases=("validation","test")
    manifests=[snapshot(d) for d in (val,hist)]
    proxies=[phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
             for d,m,p in zip((val,hist),manifests,phases)]
    r=next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec=[Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_=score_members([(*spec,r)],*manifests,TAPE,proxies[0][2])
    lock,scores=next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3]
    archive = pd.read_parquet(forecast_dir/"weekly.parquet")
    references={}
    if custom:
        references={
            "attn16_fee":(pd.read_parquet(ROOT/"outputs/industry_joint_risk_v1/report/weekly.parquet"),"static_fee"),
            "mlp64_soft":(pd.read_parquet(ROOT/"outputs/industry_mlp_width64_v1/report/weekly.parquet"),"mlp"),
        }
        if dynamic is not None:
            references["attn16_dynamic"]=(references["attn16_fee"][0],"dynamic_fee")
    table,diffs,weekly,forecasts=[],[],[],[]
    for phase,(frame,schedule,_) in zip(phases,proxies):
        days=pd.DatetimeIndex(schedule.date)
        assert len(days)==(153 if phase=="validation" else 297)
        source=score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        inputs={}
        for day,g in source.groupby("date"):
            intended=pick_targets(g,*SPEC)
            names=[s for _,s in intended]
            assert len(names)==20
            groups_held=universe.loc[names].to_numpy()
            sector=np.unique(groups_held)
            selector=np.searchsorted(groups,sector)
            loc=dates.get_loc(day)
            cols=pd.Index(symbols).get_indexer(names)
            membership=(groups_held[:,None]==sector)
            q0=membership.sum(0)/20
            U=membership/membership.sum(0)
            stock=np.zeros((len(symbols),len(sector)))
            stock[cols]=U
            present = universe.index.isin(observed.loc[day])
            B=(universe.to_numpy()[:,None]==sector)&present[:,None]
            B=B/B.sum(0)
            session=sessions.loc[day]
            i,j,k=calendar.get_indexer([session.last_session,session.entry_date,session.exit_date])
            assert 60<=i<j<k and calendar[i]<=day
            hist_returns=daily_returns.iloc[i-59:i+1].fillna(0.).to_numpy()*np.sqrt(k-j)
            mapped_cov=np.eye(len(selector)) if dynamic is None else dynamic_simple[loc][np.ix_(selector,selector)]
            V0,V1=risk_bridge(hist_returns,B,stock,mapped_cov)
            a=np.where(available[loc,selector],signal[loc,selector],0.)
            inputs[day]=(names,cols,U,q0,a,V0,V1,i,j,g.set_index("symbol").long_entry.reindex(names).to_numpy(bool))
            if dynamic is not None:
                forecasts.append(dict(phase=phase,date=day,groups=int(mask[loc].sum()),
                                      **{f"{arm}_nll":nll[loc] for arm,nll in nlls.items()}))
        for fee in (10,30):
            books={}
            arms=("b0",*references,"attention_soft","risk_fee","static_free","static_fee")
            if dynamic is not None:
                arms+=("dynamic_fee",)
            for arm in arms:
                previous=None
                def targets(g,*_):
                    nonlocal previous
                    day=g.date.iloc[0]
                    names,cols,U,q0,a,V0,V1,i,j,filled=inputs[day]
                    prior=np.zeros(len(names))
                    if previous is not None:
                        entry,old_names,old_weights=previous
                        assert entry<=i
                        relatives=(close.iloc[i][old_names]/opening.iloc[entry][old_names]).replace([np.inf,-np.inf],np.nan).fillna(1.)
                        marked=old_weights*relatives.to_numpy()
                        nav=1+np.sum(marked-old_weights)
                        assert nav>0
                        prior=pd.Series(marked/nav,index=old_names).reindex(names,fill_value=0.).to_numpy()
                    q=optimize(q0,U,prior,np.zeros_like(a) if arm=="risk_fee" else a,
                               V1 if arm=="dynamic_fee" else V0,0 if arm=="static_free" else fee)
                    w=U@q
                    if abs(w.sum()-1)>5e-13:
                        w=w/w.sum()
                    previous=(j,names,w*filled)
                    return {(1,s):v for s,v in zip(names,w)}
                if arm in ("b0","attention_soft"):
                    old_arm="b0" if arm=="b0" else "attention"
                    book=archive.query("phase==@phase and trade_bps==@fee and arm==@old_arm").copy()
                    assert pd.DatetimeIndex(book.date).equals(days)
                elif arm in references:
                    reference,old_arm=references[arm]
                    book=reference.query("phase==@phase and trade_bps==@fee and arm==@old_arm").copy()
                    assert pd.DatetimeIndex(book.date).equals(days)
                else:
                    book,_=replay(source,days,SPEC,cost_bps=fee,target_picker=targets)
                case=dict(phase=phase,arm=arm,trade_bps=fee)
                weekly.append(book.assign(**case))
                table.append(dict(**case,**metrics(book)))
                controls = ["b0"] if arm!="b0" else []
                controls += {"static_fee":["static_free","risk_fee","attention_soft",*references],
                             "dynamic_fee":["static_fee",*references]}.get(arm,[])
                for ctrl in controls:
                    diffs.append(dict(**case,control=ctrl,**paired(book.net.to_numpy(),books[ctrl].net.to_numpy())))
                books[arm]=book
            print(f"{phase} {fee} bp replayed {len(days)} weeks",flush=True)

    def save(stage):
        for name,rows in [("metrics",table),("paired",diffs)]:
            pd.DataFrame(rows).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(weekly).to_parquet(stage/"weekly.parquet",index=False)
        if dynamic is not None:
            pd.DataFrame(forecasts).to_csv(stage/"risk_scores.csv",index=False)
            pd.DataFrame(losses).to_csv(stage/"risk_loss.csv",index=False)
            torch.save(head.state_dict(),stage/"risk_head.pt")
            np.savez_compressed(stage/"dynamic_forecast.npz",dates=dates.to_numpy(),groups=groups,
                                fixed=fixed,dynamic=dynamic,arithmetic_mean=fixed_mean)
    publish(out,save)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--forecast-dir",type=Path)
    parser.add_argument("--fit-dynamic",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main(args.out.resolve(),args.forecast_dir,args.fit_dynamic)
