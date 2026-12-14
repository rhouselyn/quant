"""Conditional empirical market law fitted to real returns from one P6."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from scipy.spatial.distance import cdist, pdist

import single_p6_returns as p

OUT = Path(__file__).resolve().parents[1]
PARENT = p.ROOT / "outputs/single_p6_returns_v1/a001"
ARMS = ("mean", "net", "growth")


def data_rows(phase):
    p.OUT = OUT if phase == "history" else PARENT
    return p.rows(phase)


def parameters(states):
    scale = states.std(axis=0)
    scale[scale < 1e-8] = 1.
    width = np.median(pdist(states / scale))
    assert np.isfinite(width) and width > 0
    return scale, width


def probabilities(states, queries, scale, bandwidth):
    logits = -.5 * cdist(queries / scale, states / scale, "sqeuclidean") / bandwidth**2
    weight = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weight / weight.sum(axis=1, keepdims=True)


def crps(scenarios, weights, actual):
    order = np.argsort(scenarios)
    y, w = scenarios[order], weights[:, order]
    prefix = np.cumsum(w,axis=1) - w
    pair = (w * y * (2 * prefix + w - 1)).sum(axis=1)
    return (w * np.abs(y[None, :] - actual[:, None])).sum(axis=1) - pair


def fit():
    labels = pd.read_parquet(p.directory("train")/"labels.parquet",
                             columns=[*p.KEY,"ret","valid","exit_at","label_available_at"])
    valid = labels.valid & np.isfinite(labels.ret) & (labels.exit_at <= labels.label_available_at)
    labels = labels.loc[valid & (labels.label_available_at < pd.Timestamp("2018",tz="Asia/Shanghai"))].set_index(p.KEY)
    dates, mature, states, outcomes = [], [], [], []
    for day, names, _, x in data_rows("train"):
        if day not in labels.index.levels[0]:
            continue
        y = labels.loc[day].reindex(names).dropna(subset=["ret"])
        if len(y):
            dates.append(day)
            mature.append(y.label_available_at.max())
            states.append(x.mean(axis=0))
            outcomes.append(np.expm1(y.ret).mean())
    x, y = np.asarray(states), np.asarray(outcomes)
    early = pd.DatetimeIndex(mature) < pd.Timestamp("2014",tz="Asia/Shanghai")
    late = pd.DatetimeIndex(dates) >= pd.Timestamp("2014")
    assert not (early & late).any()
    scale, width = parameters(x[early])
    scores = {}
    for h in (.25,.5,1.,2.):
        w = probabilities(x[early], x[late], scale, h*width)
        scores[h] = float(crps(y[early],w,y[late]).mean())
    best = min(scores,key=lambda h:(scores[h],-h))
    scale, width = parameters(x)
    p.save(OUT/"law.npz",lambda target: np.savez(target,states=x,market=y,scale=scale,bandwidth=width*best))
    p.note(OUT/"fit.json",dict(weeks=len(x),early=int(early.sum()),late=int(late.sum()),
                               bandwidth_multiple=best,crps=scores,model_sha=p.sha(OUT/"law.npz")))


def factor_design(long, short, prev, budgets, delta, days):
    # For each side use x and u >= |x - prior_budget|. Missing names leave cash.
    slopes = np.zeros(4)
    constant = 0.
    means = np.zeros(2)
    exposure = np.zeros(2)
    freq = p.FEES[0][0]/10000
    for j, (new, old, n, sign) in enumerate(zip((long,short), prev, (20,10), (1,-1))):
        shared = len(new & old)
        slopes[j] -= freq*len(new-old)/n
        constant -= freq*len(old-new)*budgets[j]/n
        slopes[j+2] -= freq*shared/n
        exposure[j] = sign*len(new)/n
        means[j] = sign*sum(float(delta[s]) for s in sorted(new))/n
    slopes[:2] += means
    slopes[1] -= len(short)/10*p.FEES[0][1]*days/365
    return slopes, exposure, constant


def allocate(arm, law, weight, slopes, exposure, constant, previous):
    # x=(long,short,abs(long-prevlong),abs(short-prevshort)).
    a = np.array([[1,1,0,0],[1,0,-1,0],[-1,0,-1,0],[0,1,0,-1],[0,-1,0,-1]],float)
    b = np.array([1,previous[0],-previous[0],previous[1],-previous[1]])
    changes = np.tile(slopes,(len(law),1))
    changes[:,:2] += law[:,None]*exposure
    mean = weight @ changes
    lp = linprog(-mean, A_ub=a,b_ub=b,bounds=[(0,1)]*4,method="highs")
    if not lp.success:
        raise ValueError(lp.message)
    if arm == "net":
        return lp.x[:2]
    def utility(x):
        wealth = 1 + constant + changes @ x
        if np.any(wealth <= 0):
            raise ValueError("scenario insolvency")
        return -float(weight @ np.log(wealth)), -(weight/wealth) @ changes
    result = minimize(utility,lp.x,jac=True,bounds=[(0,1)]*4,method="SLSQP",
                      constraints=[dict(type="ineq",fun=lambda v:b-a@v,jac=lambda v:-a)],
                      options=dict(ftol=1e-12,maxiter=100))
    if not result.success or np.max(a@result.x-b)>1e-8:
        raise ValueError(result.message)
    return np.clip(result.x[:2],0,1)


def build_orders(group, state, arm, previous):
    law, weight = state
    if arm == "mean":
        return p.orders(group,"score"), previous
    g = group.rename(columns={"score":"score_long"}).copy()
    g["score_short"] = g.score_long
    basket = [set(s for _,s in p.pick_targets(g,20,0,1.,0.)),
              set(s for _,s in p.pick_targets(g,0,10,0.,1.))]
    old, budgets = previous
    slopes, expo, cost = factor_design(*basket,old,budgets,g.set_index("symbol").relative,g.borrow_days.iloc[0])
    alloc = allocate(arm,law,weight,slopes,expo,cost,budgets)
    book = {(side,s):float(budget/n) for side,n,budget,names in zip((1,-1),(20,10),alloc,basket)
            if budget > 1e-12 for s in sorted(names)}
    return book,(basket,alloc)


def evaluate(phase):
    p.OUT = OUT
    arms = list(ARMS) if phase == "validation" else p.history_gate()
    if not arms:
        p.note(OUT/"complete.json",{"passed":[],"history":"withheld"})
        return
    assert p.read(OUT/"fit.json")["model_sha"] == p.sha(OUT/"law.npz")
    with np.load(OUT/"law.npz") as fitted:
        states,law,scale,width = [fitted[k] for k in ("states","market","scale","bandwidth")]
    models = p.read(PARENT/"fit.json")["models"]
    values,scenarios = [],{}
    for day,names,ids,x in data_rows(phase):
        weights = probabilities(states,x.mean(axis=0,keepdims=True),scale,width)[0]
        proj = p.projections(x,ids)
        relative = sum(proj[k] @ np.array(models[k]["coef"][1:]) for k in ("between","within"))
        values.append(pd.DataFrame(dict(date=day,symbol=names,relative=relative,score=relative+weights@law)))
        scenarios[day] = (law,weights)
    source = pd.concat(values,ignore_index=True)
    assert np.isfinite(source[["relative","score"]].to_numpy()).all()
    p.save(OUT/(phase+"_scores.parquet"),lambda target:source.to_parquet(target,index=False))
    raw = p.directory(phase)
    tape = p.DATA/"replay_inputs_full"
    frame,calendar,_ = p.phase_proxy(raw,p.read(raw/"manifest.json"),tape/"raw_open.parquet",tape/"eligibility.parquet",phase=phase)
    start,end=p.phase_days(phase)
    calendar=calendar.loc[(calendar.date>=start)&(calendar.date<end)]
    assert len(calendar)==(153 if phase=="validation" else 295)
    frame=frame.loc[frame.date.isin(calendar.date)].merge(source,on=p.KEY,how="left",validate="one_to_one")
    refs=p.read(PARENT/"reference.json")[phase]
    metrics,ledgers,events,passed=[],[],[],[]
    for arm in arms:
        orders,previous={},([set(),set()],np.zeros(2))
        for day,g in frame.groupby("date",sort=True):
            known=g[["symbol","amount","short_ok","borrow_days","relative","score"]]
            assert known.score.notna().any()
            orders[day], previous=build_orders(known,scenarios[day],arm,previous)
        good=True
        for fee,borrow in p.FEES:
            w,e=p.replay(frame,calendar.date,(20,10,0.,0.),fee,borrow,target_picker=lambda g,*_:orders[g.date.iloc[0]])
            w=w.merge(calendar[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
            m=p.independently_calculated(w)
            v=[float(m["cagr"]),float(w.net.mean()*10000),float(m["max_drawdown"])]
            r=refs[str(fee)]
            ok=[v[0]>=r[0],v[1]>=r[1],v[2]<=r[2]]
            good &= all(ok)
            metrics.append(dict(arm=arm,fee=fee,cagr=v[0],mean_bps=v[1],max_drawdown=v[2],gross_bps=w.gross_ret.mean()*10000,
                                turnover=w.turnover.mean(),passed=all(ok),weeks=len(w)))
            ledgers.append(w.assign(arm=arm,fee=fee))
            if fee==10 and len(e):
                events.append(e.assign(arm=arm))
        if good: passed.append(arm)
    file=OUT/(phase+"_metrics.csv")
    p.save(file,lambda tmp:pd.DataFrame(metrics).to_csv(tmp,index=False))
    p.save(OUT/(phase+"_weeks.parquet"),lambda tmp:pd.concat(ledgers).to_parquet(tmp,index=False))
    p.save(OUT/(phase+"_orders.parquet"),lambda tmp:(pd.concat(events) if events else pd.DataFrame()).to_parquet(tmp,index=False))
    p.note(OUT/("validation_lock.json" if phase=="validation" else "complete.json"),dict(passed=passed,metrics_sha=p.sha(file),fit_sha=p.sha(OUT/"fit.json")))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


def preflight():
    y=np.array([-.1,.02,.2])
    w=np.array([.3,.5,.2])
    target=.04
    direct=w@abs(y-target)-.5*w@abs(y[:,None]-y[None,:])@w
    np.testing.assert_allclose(crps(y,w[None,:],np.array([target])),direct)
    # Symmetric market, free entry, fixed positive shortfall on one leg.
    for arm in ("net","growth"):
        x=allocate(arm,np.array([-.1,.1]),np.array([.5,.5]),np.array([.02,-.05,0.,0.]),np.array([1.,-1.]),0,np.zeros(2))
        np.testing.assert_allclose(x,[1.,0.],atol=1e-7)
    slopes,expo,k=factor_design({"a","b"},{"c"},[{"a","d"},{"e"}],[.6,.4],dict(a=.01,b=.02,c=-.01),7)
    x=np.array([.3,.5,.3,.1])
    actual=.3*.03/20+.5*.01/10-.001*(.3/20+.3/20+.6/20+.4/10+.5/10)-.5/10*.0835*7/365
    np.testing.assert_allclose(k+slopes@x,actual,atol=1e-13)
    p.note(OUT/"preflight.json",{"passed":True})


if __name__=="__main__":
    action=sys.argv[1]
    if action=="fit": fit()
    elif action=="preflight": preflight()
    elif action=="encode_history":
        p.OUT=OUT
        p.export("history")
    elif action in ("validation","history"): evaluate(action)
    else: raise ValueError(action)
