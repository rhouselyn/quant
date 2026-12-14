"""Price the choice between the independent stock books from the domestic interbank curve."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
ANCHOR = ROOT/"outputs/announcement_drift_v1/a001"
CAL = ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet"
URL = "https://www.chinamoney.com.cn/ags/ms/cm-u-bk-shibor/ShiborHis"
FIELDS = ["ON","1W","1M","3M"]
LEVEL = ["overnight_deviation","overnight_change"]
SHAPE = ["week_on","month_week","quarter_month","front_change"]
ARMS = {"LEVEL":LEVEL, "SHAPE":SHAPE, "JOINT":LEVEL+SHAPE, "ADAPT":LEVEL+SHAPE}
FINAL = pd.Timestamp("2026-10-09")


def dump(name, data):
    save(OUT/name, lambda p:p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8"))


def decode(content, start, end):
    j = json.loads(content)
    meta, rows = j["data"], j["records"]
    assert str(j["head"]["rep_code"]) == "200" and meta["totalCount"] == len(rows)
    assert meta["totalPageNum"] == 1 and meta["startDateCN"] == start and meta["endDateCN"] == end
    f = pd.DataFrame(rows)
    ix = pd.to_datetime(f.showDateCN)
    assert len(f) and ix.is_unique and ix.between(start,end).all()
    f = f[FIELDS].astype(float)
    assert np.isfinite(f).all().all() and f.gt(0).all().all()
    return f.set_axis(ix).sort_index().rename_axis("date")


def collect(month):
    start, end = month.strftime("%Y-%m-%d"), min(month+pd.offsets.MonthEnd(0),FINAL).strftime("%Y-%m-%d")
    path = OUT/"raw"/(start[:7]+".json")
    if not path.exists():
        for i in range(5):
            try:
                query = dict(startDate=start, endDate=end, pageNum=1, pageSize=30)
                res = requests.get(URL,params=query,timeout=(8,22),headers={"User-Agent":"Mozilla/5.0"})
                res.raise_for_status()
                decode(res.content,start,end)
                save(path,lambda p:p.write_bytes(res.content))
                break
            except (ValueError,KeyError,AssertionError,requests.RequestException):
                if i == 4:
                    raise
                time.sleep(i+1)
    return decode(path.read_bytes(),start,end), sha(path)


def build():
    months = pd.date_range("2007-01-01",FINAL,freq="MS")
    (OUT/"raw").mkdir(exist_ok=True)
    series, hashes = [], {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m,(f,h) in zip(months,pool.map(collect,months)):
            series.append(f)
            hashes[m.strftime("%Y-%m")] = h
            if len(series)%25 == 0:
                print("official months",len(series),"/",len(months),flush=True)
    curve = pd.concat(series)
    assert curve.index.is_unique and curve.index.is_monotonic_increasing
    np.testing.assert_allclose(curve.loc["2013-06-20",FIELDS],[13.444,11.004,9.399,5.803],atol=1e-6)
    path = OUT/"shibor.parquet"
    save(path,lambda p:curve.to_parquet(p))
    dump("build.json",dict(packets=hashes,observations=len(curve),data=sha(path),source=URL))


def factors(f):
    s = f["1W"]-f.ON
    return pd.DataFrame(dict(overnight_deviation=f.ON-f.ON.rolling(63,min_periods=63).median(),
                             overnight_change=f.ON.diff(5),week_on=s,month_week=f["1M"]-f["1W"],
                             quarter_month=f["3M"]-f["1M"],front_change=s.diff(5)),index=f.index)


def observation(curve,market,day):
    t = market.searchsorted(day,side="right")-1
    if t < 0:
        return None,None
    i = curve.index.searchsorted(market[t])-1
    if i < 0 or (day-curve.index[i]).days > 14 or curve.iloc[i].isna().any():
        return None,None
    assert curve.index[i] < market[t] <= day
    return curve.iloc[i],curve.index[i]


def inputs():
    seal = json.loads((OUT/"build.json").read_text())
    assert sha(OUT/"shibor.parquet") == seal["data"]
    return factors(pd.read_parquet(OUT/"shibor.parquet")),pd.DatetimeIndex(pd.read_parquet(CAL).trade_date).sort_values()


def features(rows,columns,scale):
    z = ((rows[columns]-pd.Series(scale["center"])[columns])/pd.Series(scale["spread"])[columns]).clip(-4,4).to_numpy()
    return np.column_stack((np.ones(len(z)),z,z.clip(min=0)))


def fit(x,y):
    def loss(b):
        e = x@b-y
        reg = b.copy()
        reg[0] = 0.
        return (np.mean(np.where(abs(e)<=2,.5*e**2,2*abs(e)-2))+.05*(reg@reg),
                x.T@np.clip(e,-2,2)/len(y)+.1*reg)
    res = minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"gtol":1e-8,"ftol":1e-13})
    assert res.success and max(abs(res.jac))<2e-5,res.message
    return res.x


def adjustment(x,y,exits,now,coef):
    ix = np.flatnonzero((exits<now)&np.isfinite(x).all(1)&np.isfinite(y))[-104:]
    if len(ix)<26:
        return coef,ix
    a = x[ix]
    w = .5**(np.arange(len(ix)-1,-1,-1)/52)
    w /= w.sum()
    resid = np.clip(y[ix]-a@coef,-5,5)
    return coef+np.linalg.solve((a.T*w)@a+.3*np.eye(len(coef)),a.T@(w*resid)),ix


def preflight():
    d = pd.date_range("2010-01-01",periods=90)
    q = pd.DataFrame(np.arange(360,dtype=float).reshape(90,4)+1,index=d,columns=FIELDS)
    a,t = observation(factors(q),d[:80],d[80])
    q.loc[d[79]:] = 9999
    b,u = observation(factors(q),d[:80],d[80])
    assert t == u == d[78]
    pd.testing.assert_series_equal(a,b)
    x = np.ones((90,1))
    y = np.linspace(-1,1,90)
    exits = d.tz_localize("Asia/Shanghai")
    v,ix = adjustment(x,y,exits,exits[42],np.array([.1]))
    y[42:] = 100
    v2,jx = adjustment(x,y,exits,exits[42],np.array([.1]))
    assert np.array_equal(v,v2) and np.array_equal(ix,jx) and ix[-1]==41
    dump("ready.json",dict(lag=True,settlement=True,book=sha(ANCHOR/"complete.json")))


def train():
    source,market = inputs()
    filters = [("date",">=",pd.Timestamp("2007-01-01")),("date","<",pd.Timestamp("2018-01-01"))]
    f = pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=prior.KEY+["amount","observed"],filters=filters)
    l = pd.read_parquet(prior.TRAIN/"labels.parquet",filters=filters)
    ok = l.valid & (l.decision_at<l.entry_at) & (l.entry_at<l.exit_at) & (l.exit_at<=l.label_available_at)
    ok &= l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai")
    l["payoff"] = np.expm1(l.ret.where(ok))
    f = f.merge(l[prior.KEY+["payoff","entry_at","exit_at","label_available_at"]],on=prior.KEY,validate="one_to_one")
    xs,ys,ds,known = [],[],[],[]
    for d,g in f.groupby("date"):
        row,obs = observation(source,market,d)
        universe = g[g.observed & g.amount.gt(0)]
        liquid = universe[universe.amount.rank(pct=True)>.6]
        if row is None or len(liquid)<8 or any(v.payoff.notna().mean()<.8 for v in (universe,liquid)):
            continue
        h = (g.exit_at.iloc[0]-g.entry_at.iloc[0]).days
        target = universe.payoff.sum()/len(universe)+.8*(liquid.payoff.sum()/len(liquid)+.0835*h/365)
        xs.append(row)
        ys.append(100*target)
        ds.append(d)
        known.append(g.loc[g.payoff.notna(),"label_available_at"].max())
    raw = pd.DataFrame(xs)
    scale = dict(center=raw.median().to_dict(),spread=(raw.quantile(.75)-raw.quantile(.25)).clip(lower=.01).to_dict())
    assert len(ys)>450 and max(known)<pd.Timestamp("2018",tz="Asia/Shanghai")
    fits = {a:fit(features(raw,ARMS[a],scale),np.asarray(ys)).tolist() for a in ("LEVEL","SHAPE","JOINT")}
    dump("fit.json",dict(weeks=len(ys),start=str(ds[0].date()),latest_label=str(max(known)),scale=scale,models=fits))


def evaluate(phase):
    signal = study.calendar(phase)
    arms = ["BASE",*ARMS,"HALF"] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,names = study.phase_inputs(phase,signal)
    plans = {a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,n = ("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d] = {} if pd.isna(z) else {(sgn,s):1/n for s in names.get((d,side),[])[:n]}
    if len(arms)>1:
        source,market = inputs()
        state = json.loads((OUT/"fit.json").read_text())
        phases = ["validation"] if phase=="validation" else ["validation","test"]
        nets,orders = {},{}
        for a in ("L","S"):
            nets[a] = pd.concat([pd.read_parquet(ANCHOR/f"{p}_weeks.parquet",filters=[("arm","=",a),("fee","=",10)])
                                 for p in phases]).set_index("date").sort_index()
            fills = pd.concat([pd.read_parquet(ANCHOR/f"{p}_events.parquet",columns=["date","symbol","desired"],
                                               filters=[("arm","=",a)]) for p in phases])
            orders[a] = {d:g.set_index("symbol").desired for d,g in fills.groupby("date")}
        dates = nets["L"].index
        assert dates.is_unique and dates.equals(nets["S"].index) and nets["L"].exit_at.equals(nets["S"].exit_at)
        exits = pd.DatetimeIndex(nets["L"].exit_at)
        y = (nets["L"].net-nets["S"].net).to_numpy()*100
        obs = [observation(source,market,d) for d in dates]
        rows = pd.DataFrame([r if r is not None else pd.Series(np.nan,index=LEVEL+SHAPE) for r,_ in obs],index=dates)
        trace = []
        for a in arms[1:]:
            basis = "JOINT" if a in ("ADAPT","HALF") else a
            x = features(rows,ARMS[basis],state["scale"])
            coef = np.asarray(state["models"][basis])
            for d in signal.index:
                i = dates.get_loc(d)
                now = d.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=15)
                b,ix = adjustment(x,y,exits,now,coef) if a=="ADAPT" else (coef,[])
                terms = x[i]*b
                v = float(terms.sum())
                share = .5 if a=="HALF" or not np.isfinite(v) else float(v>=0)
                book = {}
                for leg,q in (("L",share),("S",-(1-share))):
                    for sym,w in orders[leg].get(d,pd.Series(dtype=float)).items():
                        book[sym] = book.get(sym,0.)+q*w
                plans[a][d] = {(1 if w>0 else -1,sym):abs(w) for sym,w in book.items() if abs(w)>1e-12}
                trace.append(dict(date=d,arm=a,share=share,quote=obs[i][1],value=v,training=len(ix),
                                  latest_exit=exits[ix[-1]] if len(ix) else None,
                                  terms=json.dumps(terms.tolist()) if np.isfinite(v) else None))
        save(OUT/f"{phase}_signals.csv",lambda p:pd.DataFrame(trace).to_csv(p,index=False))
    pairs = [study.ledger(OUT,phase,a,frame,schedule,plans[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in ARMS and prior.gate(t,a),prior.gate)


def publish(attempt):
    src = ANCHOR/"source"
    inputs_ = [CAL,ANCHOR/"complete.json",*(prior.TRAIN/p for p in ("weekly.parquet","labels.parquet")),
               *(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events"))]
    study.publish("funding_curve",attempt,Path(__file__),ROOT/"docs/research_20261203_funding_curve_protocol.md",
                  [src/n for n in ("run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],inputs_,
                  {"preflight":["ready.json"],"build":["build.json","shibor.parquet"],"train":["fit.json"],
                   "validation":["selection.json","validation_signals.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="announcement_drift_a001_history")


if __name__ == "__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"build":build,"train":train,"validation":lambda:evaluate("validation"),
         "history":lambda:evaluate("test")}[sys.argv[1]]()
