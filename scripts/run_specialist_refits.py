"""Predict relative stock returns from settled fills of each strong one-sided portfolio."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_characteristic_books as characteristic
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
ANCHOR = ROOT/"outputs/announcement_drift_v1/a001"
FACTORS = ["ret1","ret5","ret20","vol20","amount_z20"]
RULES = ("EDGE","COST","FRICTION")
FIELDS = ["net","turnover","gross_ret","trading_cost","borrow_cost","short_w","long_w"]


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def allocate(b,alpha,previous,cost):
    if not len(b):
        return b
    scale = b/.03
    def solution(multiplier):
        v = b+scale*(alpha-multiplier)-previous
        raw = previous+np.sign(v)*np.maximum(np.abs(v)-cost*scale,0.)
        return np.clip(raw,.5*b,1.5*b)
    lo,hi = alpha.min()-cost-.1,alpha.max()+cost+.1
    for _ in range(55):
        mid = (lo+hi)/2
        if solution(mid).sum()>b.sum():
            lo = mid
        else:
            hi = mid
    w = solution((lo+hi)/2)
    np.testing.assert_allclose(w.sum(),b.sum(),atol=1e-12,rtol=0)
    return w


def sufficient(x,y,weight):
    ok = np.isfinite(y) & (weight>0)
    if ok.sum()<2:
        return None
    p = weight[ok]/weight[ok].sum()
    v = x[ok] - p@x[ok]
    ret = np.clip(y[ok],-.20,.20)
    return (v.T*p)@v,v.T@(p*(ret-p@ret))


def fit(history,close):
    valid = [h for h in history if h[0]<close][-104:]
    if len(valid)<26:
        return np.zeros(2*len(FACTORS)),len(valid),valid[-1][0] if valid else None
    w = .5**(np.arange(len(valid)-1,-1,-1)/52)
    w /= w.sum()
    cov = np.einsum("i,ijk->jk",w,np.stack([h[1] for h in valid]))
    rhs = w@np.stack([h[2] for h in valid])
    return np.linalg.solve(cov+.01*np.eye(len(rhs)),rhs),len(valid),valid[-1][0]


def preflight():
    from scipy.optimize import minimize
    rng = np.random.default_rng(42)
    b = np.array([.05,.11,.24,.4])
    a = rng.normal(0,.02,len(b))
    prev = np.array([.06,0,.30,.2])
    for c in (0.,.002):
        def objective(w):
            return -a@w+.015*np.sum((w-b)**2/b)+c*np.abs(w-prev).sum()
        opt = minimize(objective,b,method="SLSQP",bounds=list(zip(.5*b,1.5*b)),
                       constraints=[dict(type="eq",fun=lambda w:w.sum()-b.sum())],options={"ftol":1e-13,"maxiter":400})
        assert opt.success
        assert objective(allocate(b,a,prev,c))<=opt.fun+1e-9
    z = rng.normal(size=(5,10))
    y = np.array([.02,.03,.06,.01,np.nan])
    a,r = sufficient(z,y,np.ones(5))
    aa,rr = sufficient(z+3,y+.01,np.ones(5))
    np.testing.assert_allclose(a,aa,rtol=0,atol=1e-12)
    np.testing.assert_allclose(r,rr,rtol=0,atol=1e-12)
    times = pd.date_range("2010",periods=31,tz="Asia/Shanghai")
    h = [(t,a,r) for t in times]
    np.testing.assert_allclose(fit(h,times[28])[0],fit(h[:28],times[28])[0])
    assert fit(h,times[28])[1]==28 and fit(h,times[24])[0].sum()==0
    dump("fit.json",dict(cost=.002,penalty=.03,ridge=.01,halflife=52,features=FACTORS,
                         optimality=True,centering=True,maturity=True))


def prepare(phase,sides):
    signal = study.calendar(phase)
    directory = characteristic.prior.STANDARD/("validation" if phase=="validation" else "history")
    wk = pd.read_parquet(directory/"weekly.parquet",columns=["date","symbol","observed",*FACTORS])
    wk = wk[wk.observed & wk.date.isin(signal.index)].set_index(["date","symbol"])[FACTORS]
    pct = 2*wk.replace([np.inf,-np.inf],np.nan).groupby(level=0).rank(pct=True)-1
    results = {}
    for side in sides:
        events = pd.read_parquet(ANCHOR/f"{phase}_events.parquet",filters=[("arm","=",side)])
        book = pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",columns=["date","exit_at"],
                               filters=[("arm","=",side),("fee","=",10)]).set_index("date")
        assert events.side.eq(1 if side=="L" else -1).all()
        all_weeks,history = {},[]
        for d,g in events.groupby("date",sort=True):
            g = g.sort_values("symbol")
            b = g.desired.to_numpy()
            ns = g.symbol.to_list()
            idx = pd.MultiIndex.from_arrays([[d]*len(ns),ns],names=pct.index.names)
            ranks = pct.reindex(idx).fillna(0).to_numpy()
            x = np.column_stack([ranks,ranks.clip(min=0)])
            stats = sufficient(x,(g.side*g.asset_r).where(g.filled>0).to_numpy(),b)
            if stats is not None:
                history.append((book.loc[d,"exit_at"],*stats))
            all_weeks[d] = ns,b,x
        assert pd.DatetimeIndex([h[0] for h in history]).is_monotonic_increasing
        results[side] = all_weeks,history
    return results


def evaluate(phase):
    import rank_risk_parent as stats
    signal = study.calendar(phase)
    frame,schedule,original = study.phase_inputs(phase,signal)
    if phase=="validation":
        sides = {s:RULES for s in ("L","S")}
    else:
        lock = json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        sides = {s:[a.split("_")[1]] for s,a in lock["sides"].items()}
    orders = {"BASE":{}}
    for d,z in signal.items():
        side,sign,cap = ("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d] = {} if pd.isna(z) else {(sign,n):1/cap for n in original.get((d,side),[])[:cap]}
    data = prepare(phase,sides) if sides else {}
    older = prepare("validation",sides) if sides and phase=="test" else {}
    trace,decisions = [],[]
    for s,rules in sides.items():
        weeks,history = data[s]
        if s in older:
            history = older[s][1]+history
        previous = {k:{} for k in rules}
        sign = 1 if s=="L" else -1
        for a in [s,*[s+"_"+k for k in rules]]:
            orders[a] = {}
        for d in signal.index:
            close = d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
            coef,count,last = fit(history,close)
            assert last is None or last<close
            ns,b,x = weeks.get(d,([],np.empty(0),np.empty((0,len(coef)))))
            edge = (x-(b@x/b.sum()))@coef if len(b) else np.empty(0)
            orders[s][d] = {(sign,n):v for n,v in zip(ns,b)}
            decisions.append(dict(date=d,side=s,training_weeks=count,latest_exit=last,coefficients=json.dumps(coef.tolist())))
            for k in rules:
                prev = np.array([previous[k].get(n,0.) for n in ns])
                alpha = np.zeros_like(edge) if k=="FRICTION" else edge
                w = allocate(b,alpha,prev,.002 if k!="EDGE" else 0.) if count>=26 else b
                previous[k] = dict(zip(ns,w))
                orders[s+"_"+k][d] = {(sign,n):v for n,v in previous[k].items()}
                trace.extend(dict(date=d,arm=s+"_"+k,symbol=n,base=o,target=v,expected=g)
                             for n,o,v,g in zip(ns,b,w,edge))
    save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(decisions).to_csv(p,index=False))
    save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(trace).to_parquet(p,index=False))
    pairs = []
    for a in orders:
        pair = study.ledger(OUT,phase,a,frame,schedule,orders[a])
        if a in sides:
            ref = pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",filters=[("arm","=",a)]).set_index(["date","fee"])
            got = pair[0].set_index(["date","fee"])[FIELDS]
            np.testing.assert_allclose(got,ref.loc[got.index,FIELDS],atol=1e-12,rtol=0)
        pairs.append(pair)
    study.finish(OUT,phase,list(orders),pairs,lambda t,a:False,lambda t,a:False)
    path = OUT/f"{phase}_metrics.csv"
    t = pd.read_csv(path,dtype={"period":str})
    ann = t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    w = pd.concat([p[0] for p in pairs])
    wins,rows = {},[]
    for s,ks in sides.items():
        ok = [s+"_"+k for k in ks if k!="FRICTION" and characteristic.pure_gate(t,s+"_"+k,s)]
        if ok:
            wins[s] = max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee,g in w.groupby("fee"):
            values = g.pivot(index="date",columns="arm",values="net")
            for k in ks:
                a = s+"_"+k
                rows.append(dict(arm=a,fee=fee,**stats.paired(values[a].to_numpy(),values[s].to_numpy())))
    pp = OUT/f"{phase}_pure_pairs.csv"
    save(pp,lambda p:pd.DataFrame(rows,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=wins,metrics=sha(path),pairs=sha(pp)))


def publish(attempt):
    src=ANCHOR/"source"
    deps=[src/n for n in ("run_characteristic_books.py","run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[ANCHOR/"complete.json",*(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events")),
           *(characteristic.prior.STANDARD/ph/"weekly.parquet" for ph in ("validation","history"))]
    study.publish("specialist_refits",attempt,Path(__file__),ROOT/"docs/research_20261203_specialist_refits_protocol.md",deps,files,
                  {"preflight":["fit.json"],"validation":["pure_lock.json","selection.json","validation_decisions.csv"],
                   "history":["pure_history.json","complete.json"]},prerequisite=["matched_single_sides_a001_history","announcement_drift_a001_history"])


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
