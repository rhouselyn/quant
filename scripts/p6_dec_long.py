"""P6/B0 two-long-sleeve validation on the original 153-week execution calendar."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
from scipy.special import ndtr, logsumexp
from sklearn.covariance import ledoit_wolf


SNAP = Path("outputs/dataset_v2/standard_v1/snapshots/validation")
P6 = Path("outputs/p6_muon_seeds_v1")
MODEL = "P6_MUON_SQRELU"
BOOK = P6 / "orders" / MODEL / "validation/L20.parquet"
ROSTER = Path("outputs/hybrid_benchmark_v1/a001/validation_orders.parquet")
REFERENCE = Path("outputs/pure_hybrid_rosters_v1/a001/validation_weeks.parquet")
RAW = Path("data/akshare_580_daily/daily_raw/daily.parquet")
ADJ = Path("data/akshare_580_daily/daily_hfq/daily.parquet")
CAL = Path("data/ashare_v2/calendar/sina_trade_dates.parquet")
ARMS = ("B0_EQ", "ES_STRESS", "ES_B_ONLY", "ES_ALL", "P6_DIRECT", "MU20",
        "MU20_BUDGET", "ENDS_EQ", "ENDS_MINVAR", "ENDS_MINVAR_BETA")


def seed_paths(seed):
    base = P6 / f"seed{seed}"
    return (base / "selections" / MODEL / "lock.json",
            base / "scores" / MODEL / "validation.parquet")


def input_paths(root):
    paths = [BOOK, ROSTER, REFERENCE, RAW, ADJ, CAL,
             *[SNAP / f for f in ("labels.parquet", "sessions.parquet", "weekly.parquet",
                                   "universe.csv", "manifest.json")],
             *[p for s in range(42, 47) for p in seed_paths(s)]]
    return [Path(root) / p for p in paths]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def panels(root, frame):
    floor = pd.Timestamp("2014-01-01")
    dates = [("date", ">=", floor), ("date", "<=", frame.date.max())]
    sess = pd.read_parquet(root / SNAP / "sessions.parquet", filters=dates).dropna(
        subset=["entry_at", "exit_at"]).set_index("date")
    assert (sess.exit_at.iloc[:-1].array == sess.entry_at.iloc[1:].array).all()
    labels = pd.read_parquet(root / SNAP / "labels.parquet", filters=dates)
    labels = labels[labels.valid & labels.ret.notna()].copy()
    assert (labels.label_available_at == labels.exit_at.dt.normalize() + pd.Timedelta(hours=18)).all()
    returns = np.expm1(labels.pivot(index="date", columns="symbol", values="ret")).reindex(sess.index)
    week = pd.read_parquet(root / SNAP / "weekly.parquet", columns=["symbol","date","amount"], filters=dates)
    amount = week.pivot(index="date", columns="symbol", values="amount").reindex_like(returns)
    liquid = amount.where(amount > 0).rank(axis=1, pct=True).gt(.6)
    calendar = pd.DatetimeIndex(pd.read_parquet(root / CAL).trade_date)
    # The 90-day warm-up precedes even the unused 2014 scenarios.
    raw = pd.read_parquet(root / RAW, columns=["date","symbol","open","close","volume"],
        filters=[("date", ">=", floor - pd.Timedelta(days=90)), ("date", "<=", sess.exit_date.max())])
    raw = raw[raw.date.isin(calendar) & raw.open.gt(0) & raw.close.gt(0) & raw.volume.gt(0)].sort_values(["symbol","date"])
    gap = raw.open / raw.groupby("symbol").close.shift() - 1
    band = np.select([raw.symbol.str.endswith(".BJ"), raw.symbol.str.startswith("688"),
        raw.symbol.str.startswith(("300","301")) & raw.date.ge("2020-08-24")], [.298,.198,.198], .098)
    def flags(values, days):
        m = raw.assign(flag=values).pivot(index="date", columns="symbol", values="flag")
        m = m.reindex(index=days, columns=returns.columns).fillna(False)
        m.index = sess.index
        return m
    good = liquid & flags(gap < band, sess.entry_date) & flags(gap > -band, sess.exit_date)
    market = returns.where(good).mean(axis=1).where(returns.where(good).count(axis=1) >= 30)
    liquid_v = frame[frame.amount.gt(0)].copy()
    observed = liquid_v[liquid_v.groupby("date").amount.rank(pct=True).gt(.6)
                        & liquid_v.long_entry & ~liquid_v.long_close].groupby("date").long_r.agg(["mean","count"])
    np.testing.assert_allclose(market.reindex(observed.index), observed["mean"].where(observed["count"].ge(30)),
                               atol=1e-12, rtol=0)
    # Friday mark for last week's filled positions. Missing closes carry the last known mark.
    adj = pd.read_parquet(root / ADJ, columns=["date","symbol","open","close"],
        filters=[("date", ">=", frame.date.min()-pd.Timedelta(days=15)), ("date", "<=", frame.date.max())])
    opens = adj.pivot(index="date", columns="symbol", values="open").where(lambda x: x > 0)
    close = adj.pivot(index="date", columns="symbol", values="close").where(lambda x: x > 0)
    return sess, returns, market, opens, close, calendar


def mixtures(root):
    means, scales = [], []
    for seed in range(42,47):
        lockfile, scorefile = seed_paths(seed)
        lock = json.loads((root / lockfile).read_text(encoding="utf8"))
        assert lock["validation_scores_sha256"] == digest(root / scorefile)
        assert lock["distribution_family"] == "normal_log" and len(lock["long_epochs"]) == 3
        f = pd.read_parquet(root / scorefile, filters=[("epoch","in",lock["long_epochs"])],
                            columns=["date","symbol","epoch","available","mu_log","scale_log"])
        f["date"] = pd.to_datetime(f.date)
        f = f[f.available & np.isfinite(f.mu_log) & np.isfinite(f.scale_log) & f.scale_log.gt(0)]
        means.append(f.pivot(index=["date","symbol"], columns="epoch", values="mu_log"))
        scales.append(f.pivot(index=["date","symbol"], columns="epoch", values="scale_log")
                      * lock["normal_scale_multiplier"])
    m = pd.concat(means, axis=1, join="inner").dropna().astype(float)
    s = pd.concat(scales, axis=1, join="inner").loc[m.index].astype(float)
    assert m.shape[1] == s.shape[1] == 15 and np.isfinite(s).all().all()
    mu = m.mean(axis=1)
    sigma = np.sqrt((s.to_numpy()**2 + (m.to_numpy()-mu.to_numpy()[:,None])**2).mean(axis=1))
    return pd.DataFrame(dict(mu=mu, sigma=sigma)), m, s


def es_weights(r, groups, prior, arm):
    """RU linear program followed by minimum L1 distance to equal weights on the optimal face."""
    k = len(r)
    assert r.shape == (k,20)
    # Decision coordinates: ten defensive slots, eta, k hinges, ten turnover distances.
    n = 21 + k
    ix = np.eye(10)
    lower = np.r_[[.025]*10, -np.inf, np.zeros(k+10)]
    upper = np.r_[[.075]*10, np.inf, np.full(k+10,np.inf)]
    c = np.r_[np.zeros(10), 1., np.full(k,1/(.4*k)), np.full(10,.001)]
    a = np.block([[-r[:,10:], -np.ones((k,1)), -np.eye(k), np.zeros((k,10))],
                  [ix, np.zeros((10,k+1)), -ix], [-ix,np.zeros((10,k+1)), -ix]])
    bound = np.r_[np.zeros(k) if arm == "ES_B_ONLY" else .05*r[:,:10].sum(axis=1),
                  prior[10:], -prior[10:]]
    for group in np.unique(groups):
        flag = groups == group
        a = np.vstack((a,np.r_[flag[10:].astype(float),np.zeros(n-10)]))
        bound = np.r_[bound, max(.25,.05*flag.sum())-.05*flag[:10].sum()]
    total = np.r_[np.ones(10),np.zeros(n-10)][None,:]
    fit = linprog(c,A_ub=a,b_ub=bound,A_eq=total,b_eq=[.5],bounds=list(zip(lower,upper)),method="highs")
    if not fit.success:
        raise ValueError(f"ES solve failed: {fit.message}")
    original = np.vstack((a,c))
    a2 = np.block([[original,np.zeros((len(original),10))],
                   [ix,np.zeros((10,n-10)),-ix],[-ix,np.zeros((10,n-10)),-ix]])
    fit2 = linprog(np.r_[np.zeros(n),np.ones(10)],A_ub=a2,
        b_ub=np.r_[bound, fit.fun+1e-10,np.full(10,.05),np.full(10,-.05)],
        A_eq=np.c_[total,np.zeros((1,10))], b_eq=[.5], bounds=[*zip(lower,upper),*[(0,None)]*10],
        method="highs",options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not fit2.success:
        raise ValueError(f"ES tie break failed: {fit2.message}")
    return np.r_[np.full(10,.05),fit2.x[:10]]


def minvar(r, market, groups, prior, split, beta_cap):
    n = r.shape[1]
    eq = np.full(n,.05)
    covariance, _ = ledoit_wolf(r)
    beta = ((r-r.mean(axis=0)).T@(market-market.mean())) / ((market-market.mean())**2).sum()
    # Auxiliary absolute changes turn the turnover budget into linear constraints.
    same = np.c_[np.vstack([np.arange(n)<split,np.arange(n)>=split]),np.zeros((2,n))]
    same = same[same.any(axis=1)]
    left = np.block([[np.eye(n),-np.eye(n)],[-np.eye(n),-np.eye(n)]])
    high = np.r_[prior,-prior]
    for group in np.unique(groups):
        mask = groups==group
        left = np.vstack((left,np.r_[mask,np.zeros(n)]))
        high = np.r_[high,max(.25,eq[mask].sum())]
    if beta_cap:
        left = np.vstack((left,np.r_[beta,np.zeros(n)]))
        high = np.r_[high,beta@eq]
    left = np.vstack((left,np.r_[np.zeros(n),np.ones(n)]))
    high = np.r_[high,np.abs(eq-prior).sum()]
    start = np.r_[eq,np.abs(eq-prior)]
    cov = covariance/max(np.trace(covariance)/n,1e-12)
    fit = minimize(lambda x:x[:n]@cov@x[:n], start,
        jac=lambda x:np.r_[2*cov@x[:n],np.zeros(n)], method="SLSQP",
        bounds=Bounds(np.r_[eq*.5,np.zeros(n)],np.r_[eq*1.5,np.full(n,np.inf)]),
        constraints=[LinearConstraint(same,same@start,same@start),LinearConstraint(left,-np.inf,high)],
        options={"ftol":1e-10,"maxiter":400})
    if not fit.success or np.max(left@fit.x-high)>1e-7 or np.max(abs(same@(fit.x-start)))>1e-7:
        raise ValueError(f"Minimum variance solve failed: {fit.message}")
    return fit.x[:n]


def plan(arm, names, split, groups, hist, market, recent, prior, mu_budget):
    w = np.full(len(names),.05)
    common = hist.loc[:,names].join(market.rename("market")).dropna()
    detail = dict(common=len(common), historical_stress_n=0, fallback="")
    if arm.startswith("ES_"):
        k = int(np.ceil(len(common)*.25))
        stress = common.sort_values("market",kind="stable").iloc[:k]
        stress = stress[stress.market.lt(0)]
        detail["historical_stress_n"] = len(stress)
        if len(names)!=20 or len(common)<104 or (arm!="ES_ALL" and len(stress)<26):
            detail["fallback"] = "coverage_or_short_roster"
        else:
            w = es_weights((common if arm=="ES_ALL" else stress)[names].to_numpy(), groups, prior, arm)
    elif arm.startswith("ENDS_MINVAR"):
        common = common.loc[common.index.isin(recent)]
        detail["common"] = len(common)
        if not names or len(common)<26 or common.market.var()<1e-14:
            detail["fallback"] = "coverage_or_market_variance"
        else:
            w = minvar(common[names].to_numpy(), common.market.to_numpy(), groups, prior, split,
                       arm=="ENDS_MINVAR_BETA")
    elif arm=="MU20_BUDGET" and len(names):
        w[:] = mu_budget/len(names)
    assert np.isfinite(w).all() and (w>=0).all() and w.sum()<=1+1e-10
    return pd.Series(w,index=names,dtype=float), detail


def atomic_table(path, table):
    temp = path.with_name(path.name+".tmp")
    table.to_parquet(temp,index=False)
    temp.replace(path)


def tail_mean(values, fraction=.1):
    return np.sort(values,axis=-1)[...,:int(np.ceil(fraction*values.shape[-1]))].mean(axis=-1)


def summarize(w):
    rows = []
    comp = {"B0_EQ":"B0_EQ","ES_STRESS":"B0_EQ","ES_B_ONLY":"B0_EQ","ES_ALL":"B0_EQ",
            "P6_DIRECT":"P6_DIRECT", "MU20":"P6_DIRECT","MU20_BUDGET":"MU20",
            "ENDS_EQ":"MU20_BUDGET","ENDS_MINVAR":"ENDS_EQ","ENDS_MINVAR_BETA":"ENDS_MINVAR"}
    for (arm,fee), f in w.groupby(["arm","fee"]):
        ref = w[w.arm.eq(comp[arm]) & w.fee.eq(fee)].set_index("date")
        for period,g in [("all",f),*f.groupby(f.date.dt.year)]:
            v = g.net.to_numpy()
            b = ref.loc[g.date].net.to_numpy()
            wealth = np.r_[1.,np.cumprod(1+v)]
            stress = g[g.stress]
            down = g[g.market.lt(0)]
            core_loss = stress[stress.a_net.lt(0)]
            out = dict(arm=arm,reference=comp[arm],fee=fee,period=str(period),weeks=len(g),
                mean_net=v.mean(),tail10=tail_mean(v),worst=v.min(),mean_delta=(v-b).mean(),
                tail10_delta=tail_mean(v)-tail_mean(b),ex_best3_delta=np.sort(v-b)[:-3].mean(),
                mdd=(1-wealth/np.maximum.accumulate(wealth)).max(),
                downside_beta=down.net.cov(down.market)/down.market.var() if len(down)>=2 else np.nan,
                stress_n=len(stress), stress_es=-tail_mean(stress.net.to_numpy(),.4) if len(stress) else np.nan,
                stress_core_loss_n=len(core_loss),B_positive_given_A_loss=(core_loss.b_net>0).mean(),
                B_mean_given_A_loss=core_loss.b_net.mean(),actual_equity=g.equity.mean(),
                turnover=g.turnover.mean(),cost=g.trading_cost.mean(),fallbacks=g.fallback.ne("").sum(),
                A_B_corr=g.a_net.corr(g.b_net) if g.a_net.std()>0 and g.b_net.std()>0 else np.nan)
            if period=="all":
                n=len(g)
                idx=(np.random.default_rng(42).integers(0,n-7,(5000,int(np.ceil(n/8))))[:,:,None]
                     + np.arange(8)).reshape(5000,-1)[:,:n]
                for key,boot in [("mean",(v[idx]-b[idx]).mean(axis=1)),
                                 ("tail10",tail_mean(v[idx])-tail_mean(b[idx]))]:
                    out[key+"_delta_lo"],out[key+"_delta_hi"]=np.quantile(boot,[.025,.975])
                loss_mask = (g.stress & g.a_net.lt(0)).to_numpy()[idx]
                counts = loss_mask.sum(axis=1)
                boot = np.divide((g.b_net.to_numpy()[idx]*loss_mask).sum(axis=1),counts,
                                 out=np.full(len(counts),np.nan),where=counts>0)
                if np.isfinite(boot).any():
                    out["B_loss_week_lo"],out["B_loss_week_hi"]=np.nanquantile(boot,[.025,.975])
            rows.append(out)
    return pd.DataFrame(rows)


def calibrate(g, returns, means, scales, date, a, b, stress, industry):
    observed = np.log1p(returns.reindex(g.index)).to_numpy()
    mu = g.mu.to_numpy()
    m, s = means.loc[date].reindex(g.index).to_numpy(), scales.loc[date].reindex(g.index).to_numpy()
    z = (observed[:,None]-m)/s
    pit = ndtr(z).mean(axis=1)
    nll = -(logsumexp(-.5*z*z-np.log(s)-.5*np.log(2*np.pi),axis=1)-np.log(15))
    def qnorm(q):
        low, high = (m-9*s).min(axis=1), (m+9*s).max(axis=1)
        for _ in range(27):
            mid = (low+high)/2
            below = ndtr((mid[:,None]-m)/s).mean(axis=1)<q
            low, high = np.where(below,mid,low),np.where(below,high,mid)
        return (low+high)/2
    table = pd.DataFrame(dict(date=date,symbol=g.index,stress=stress,industry=industry.reindex(g.index).to_numpy(),
        sleeve=np.select([g.index.isin(a),g.index.isin(b)],["A","B"],"other"),
        sigma=g.sigma.to_numpy(),observed=observed,mu=mu,nll=nll,pit=pit,
        squared_error=(observed-mu)**2,mean_error=observed-mu,
        cover50=np.where(np.isfinite(pit),(pit>=.25)&(pit<=.75),np.nan),
        cover90=np.where(np.isfinite(pit),(pit>=.05)&(pit<=.95),np.nan),
        width50=qnorm(.75)-qnorm(.25),width90=qnorm(.95)-qnorm(.05)))
    table["sigma_bucket"] = pd.qcut(table.sigma.rank(method="first"),5,labels=False)
    return table


def run(root,out):
    frame = pd.read_parquet(root / BOOK)
    roster = pd.read_parquet(root / ROSTER).query("side==1").sort_values(["date","rank"])
    archived = pd.read_parquet(root / REFERENCE,filters=[("arm","=","L")]).set_index(["fee","date"])
    industry = pd.read_csv(root / SNAP / "universe.csv").set_index("symbol").industry_id.fillna(-1)
    summary, means, scales = mixtures(root)
    sessions, returns, market, opens, close, calendar = panels(root,frame)
    prior = {(k,f):pd.Series(dtype=float) for k in ARMS for f in (10,30)}
    prior_group = {a:{} for a in ARMS}
    marked = {a:pd.Series(dtype=float) for a in ARMS}
    weekly, items, probabilities = [], [], []
    assert frame.date.nunique()==153
    for date,frame_day in frame.groupby("date",sort=True):
        day = frame_day.set_index("symbol")
        decision = day.decision_at.iloc[0]
        observed = sessions.index[(sessions.exit_at.dt.normalize()+pd.Timedelta(hours=18))<=decision]
        history = returns.loc[observed[-156:]]
        mh = market.reindex(history.index)
        threshold = min(0.,mh.quantile(.25))
        is_stress = bool(market.loc[date]<threshold)
        cutoff = calendar[calendar<=date][-252]
        recent = sessions.index[sessions.entry_date.ge(cutoff)]
        g = summary.loc[date].sort_index()
        direct = day[day.score_long.notna() & day.score_short.notna()].sort_index().score_long.sort_values(
            ascending=False,kind="stable").head(20).index.tolist()
        # Preserve the probability model's common availability mask; both parent legs were rank fused.
        g = g.loc[g.index.isin(day.index[day.score_long.notna() & day.score_short.notna()])]
        a = (g.mu+g.sigma).sort_values(ascending=False,kind="stable").head(10).index.tolist()
        low = (g.mu-g.sigma)[g.mu>0].sort_values(kind="stable")
        b = low[~low.index.isin(a)].head(10).index.tolist()
        overlap = len(set(a)&set(low.head(10).index))
        mu_names = g.mu.sort_values(ascending=False,kind="stable").head(20).index.tolist()
        b0 = roster.loc[roster.date.eq(date),"symbol"].tolist()
        assert b0 and len(set(b0))==len(b0)
        probabilities.append(calibrate(g,returns.loc[date],means,scales,date,a,b,is_stress,industry))
        for arm in ARMS:
            names = (b0 if arm=="B0_EQ" or arm.startswith("ES_") else direct if arm=="P6_DIRECT" else
                     mu_names if arm.startswith("MU20") else a+b)
            split = len(a) if arm.startswith("ENDS_") else min(10,len(names))
            groups = industry.loc[names].to_numpy()
            mark = marked[arm].reindex(names,fill_value=0.).to_numpy()
            w, detail = plan(arm,names,split,groups,history,mh,recent,mark,.05*(len(a)+len(b)))
            group = {s:("A" if i<split else "B") for i,s in enumerate(names)}
            fills = w[day.loc[names,"long_entry"].astype(bool)]
            assets = day.loc[fills.index,"long_r"].fillna(0.)
            pnl = fills*assets
            for fee in (10,30):
                prev = prior[arm,fee]
                changes = fills.subtract(prev,fill_value=0.).abs()
                cost = changes.sum()*fee/1e4
                net = pnl.sum()-cost
                a_cost = changes[[group.get(s,prior_group[arm].get(s))=="A" for s in changes.index]].sum()*fee/1e4
                a_gross = pnl.reindex(names[:split]).sum()
                weekly.append(dict(arm=arm,fee=fee,date=date,market=market.loc[date],threshold=threshold,
                    stress=is_stress,net=net,gross_ret=pnl.sum(),equity=fills.sum(),intended=w.sum(),
                    turnover=changes.sum(),trading_cost=cost,a_net=a_gross-a_cost,
                    b_net=pnl.sum()-a_gross-(cost-a_cost),a_gross=a_gross,b_gross=pnl.sum()-a_gross,
                    a_cost=a_cost,b_cost=cost-a_cost,a_equity=fills.reindex(names[:split]).sum(),
                    b_equity=fills.reindex(names[split:]).sum(),raw_overlap=overlap,**detail))
                prior[arm,fee]=fills*(1+assets)/(1+net)
                if fee==10:
                    # Compute the next mark from observations published by its decision, never its entry.
                    next_day = sessions.index[sessions.index>date][:1]
                    if len(next_day):
                        entry = sessions.loc[date,"entry_date"]
                        if entry in opens.index and len(fills):
                            buys = opens.loc[entry,fills.index]
                            last = close.loc[entry:next_day[0],fills.index].ffill()
                            ratio = (last.iloc[-1]/buys).fillna(1.) if len(last) else pd.Series(1.,index=fills.index)
                            marked[arm] = fills*ratio/(1+(fills*(ratio-1)).sum()-cost)
                        else:
                            marked[arm] = fills/(1-cost)
                    items.extend(dict(date=date,arm=arm,symbol=s,sleeve=group[s],rank=i+1,
                        target=w[s],prior_estimate=mark[i],opening_prior=prev.get(s,0.),
                        filled=fills.get(s,0.),gross=pnl.get(s,0.)) for i,s in enumerate(names))
            prior_group[arm] = group
    w = pd.DataFrame(weekly)
    b0 = w[w.arm.eq("B0_EQ")].set_index(["fee","date"])
    for k,old in (("net","net"),("turnover","turnover"),("equity","long_w"),("gross_ret","gross_ret")):
        np.testing.assert_allclose(b0[k],archived.loc[b0.index,old],atol=1e-12,rtol=0)
    metrics = summarize(w)
    df = metrics[metrics.period.eq("all")].set_index(["arm","fee"])
    comparisons = {}
    for arm in ("ES_STRESS","ES_B_ONLY","ES_ALL","ENDS_EQ","ENDS_MINVAR","ENDS_MINVAR_BETA"):
        sub = df.loc[arm]
        comparisons[arm] = bool(sub.tail10_delta.loc[10]>0 and sub.tail10_delta.loc[30]>=0 and
                                sub.mean_delta.min()>=0)
    es_pass = bool(comparisons["ES_STRESS"] and (df.loc["ES_STRESS"].stress_es < df.loc["B0_EQ"].stress_es).all())
    out.mkdir(parents=True,exist_ok=True)
    files = {}
    for name,table in [("weeks",w),("orders",pd.DataFrame(items)),("metrics",metrics),
                       ("calibration",pd.concat(probabilities,ignore_index=True))]:
        path = out/f"q3_{name}.parquet"
        atomic_table(path,table)
        files[path.name] = digest(path)
    receipt = dict(stage="validation",weeks=153,arms=list(ARMS),fees_bps=[10,30],files=files,
        paired_seed=42,block_weeks=8,draws=5000,b0_parent_reproduced_atol=1e-12,
        risk_screen=comparisons,es_stress_screen_and_mechanism=es_pass,
        market="top 40% amount, both open fills, >=30; matches original validation proxy at 1e-12",
        drift_estimator="Last observed adjusted close by Friday / prior adjusted entry, net of actual prior main fee",
        es_tiebreak="minimum L1 distance to equal-weight portfolio on the optimal face",
        historical_replay_authorized_by_receipt=False)
    tmp = out/"q3_complete.json.tmp"
    tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(out/"q3_complete.json")
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.root,args.out)
