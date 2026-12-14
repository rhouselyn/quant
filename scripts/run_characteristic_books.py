"""Train an additive payoff model separately in each side's stock universe."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
RAW = ROOT / "data/akshare_580_daily/daily_raw/daily.parquet"
FIN = ROOT / "data/akshare_580_daily/fin_indicators/yjbb_raw.parquet"
PARENT = ROOT / "outputs/side_experts_v1/a001"
PRICE = ["float_cap","turnover","price","ret1","ret5","ret20","ret60","vol20","d_on","d_in"]
FUND = ["bp","cash_yield","roe","rev_yoy"]
MODELS = ("PRICE","FUND","RISK")
POLICIES = ("FUND_HALF","FUSION_HALF","FUSION_SWITCH")
SIDES = ("L","S")


def dump(name, value):
    save(OUT/name, lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def releases(y):
    y = y.dropna(subset=["ann_date","report_date"]).copy()
    lag = y.report_date.dt.month.map({3:30,6:62,9:31,12:120})
    y["release"] = pd.concat([y.ann_date,y.report_date+pd.to_timedelta(lag,unit="D")],axis=1).max(axis=1)+pd.Timedelta(days=1)
    y = y.sort_values(["release","symbol","report_date"])
    keep = y.report_date.eq(y.groupby("symbol").report_date.cummax())
    return y[keep].drop_duplicates(["symbol","release"],keep="last")


def features(directory, dates=None):
    technical = PRICE[3:]
    week = pd.read_parquet(directory/"weekly.parquet",columns=["date","symbol","observed","amount",*technical])
    week = week[week.observed]
    if dates is not None:
        week = week[week.date.isin(dates)]
    daily = pd.read_parquet(RAW,columns=["date","symbol","close","volume","turnover","outstanding_share"],
                            filters=[("date",">=",week.date.min()-pd.Timedelta(days=7)),("date","<=",week.date.max())])
    daily = daily[daily.volume.gt(0) & daily.close.gt(0)].sort_values("date")
    daily["date"] = daily.date + pd.to_timedelta((4-daily.date.dt.weekday)%7,unit="D")
    d = daily.drop_duplicates(prior.KEY,keep="last").copy()
    d["float_cap"] = d.close * d.outstanding_share.where(d.outstanding_share.gt(0))
    wk = week.merge(d[prior.KEY+["close","turnover","float_cap"]],on=prior.KEY,how="left",validate="one_to_one")
    y = releases(pd.read_parquet(FIN)).rename(columns={"symbol":"code"}).sort_values("release")
    wk["code"] = wk.symbol.str.split(".").str[0]
    wk["date"] = wk.date.astype("datetime64[ns]")
    f = pd.merge_asof(wk.sort_values("date"),y,on=None,left_on="date",right_on="release",by="code",direction="backward")
    assert (f.release.dropna() <= f.loc[f.release.notna(),"date"]).all()
    f["price"], f["bp"], f["cash_yield"] = f.close, f.bps/f.close, f.ocfps/f.close
    f.loc[(f.date-f.report_date).dt.days.gt(550),FUND] = np.nan
    f = f.set_index(prior.KEY).sort_index()
    raw = f[PRICE+FUND].replace([np.inf,-np.inf],np.nan)
    scaled = (2*raw.groupby(level=0).rank(pct=True)-1).fillna(0)
    scaled["liquid"] = f.amount.where(f.amount.gt(0)).groupby(level=0).rank(pct=True).gt(.6)
    return scaled, dict(rows=len(raw), financial_nonmissing=raw[FUND].notna().mean().to_dict())


def design(f, model):
    cols = PRICE if model == "PRICE" else PRICE + FUND
    x = f[cols].to_numpy(float)
    return np.column_stack([x,np.maximum(x,0)])


def estimate(x, r, dates, side, risk):
    y = (1 if side == "L" else -1)*r - (.5*r**2 if risk else 0.)
    y = pd.Series(y,index=dates)
    y -= y.groupby(level=0).transform("mean")
    w = 1 / (len(dates.unique())*y.groupby(level=0).transform("size").to_numpy())
    return np.linalg.solve(x.T@(w[:,None]*x) + .005*np.eye(x.shape[1]), x.T@(w*y.to_numpy()))


def preflight():
    d = pd.DataFrame({"symbol":["A","A"],"report_date":pd.to_datetime(["2010-03-31","2010-06-30"]),
                      "ann_date":pd.to_datetime(["2011-01-01","2010-09-15"])})
    kept = releases(d)
    assert list(kept.report_date) == [d.report_date[1]] and kept.release.iloc[0] == pd.Timestamp("2010-09-16")
    dates = pd.Index([1,1,2,2,3,3])
    x = np.arange(12).reshape(6,2)/12
    r = np.array([.01,.02,-.01,.05,.06,.02])
    for name in MODELS:
        for side in SIDES:
            a = estimate(x,r,dates,side,name=="RISK")
            np.testing.assert_array_equal(a,estimate(x,r,dates,side,name=="RISK"))
    dump("ready.json",dict(release_order=True, closed_form_resume=True, sides=list(SIDES)))


def train():
    f, coverage = features(prior.TRAIN)
    labels = pd.read_parquet(prior.TRAIN/"labels.parquet")
    v = (labels.valid & np.isfinite(labels.ret) & labels.decision_at.lt(labels.entry_at)
         & labels.entry_at.lt(labels.exit_at) & labels.exit_at.le(labels.label_available_at)
         & labels.label_available_at.lt(pd.Timestamp("2018-01-01",tz="Asia/Shanghai")))
    f = f.join(np.expm1(labels[v].set_index(prior.KEY).ret).rename("r"),how="inner")
    fits = {}
    for side in SIDES:
        g = f if side == "L" else f[f.liquid]
        g = g[g.r.groupby(level=0).transform("size").ge(20)]
        days = g.index.get_level_values(0)
        assert days.max() < pd.Timestamp("2018-01-01") and days.nunique() >= 700
        fits[side] = dict(weeks=days.nunique(),rows=len(g),first=str(days.min().date()),last=str(days.max().date()),
                          betas={name:estimate(design(g,name),g.r.to_numpy(),days,side,name=="RISK").tolist()
                                 for name in MODELS})
    dump("fit.json", dict(fits=fits,coverage=coverage))


def mix(a,b):
    union = dict(a)
    for k, w in b.items():
        union[k] = union.get(k,0.) + w
    return {k:w/2 for k,w in union.items()}


def pure_gate(t, name, ref):
    all_rows=t[t.period.eq("all")].set_index(["arm","fee"]).sort_index()
    a,b=all_rows.loc[name],all_rows.loc[ref]
    return bool((a.cagr>b.cagr).all() and (a.max_drawdown<b.max_drawdown).all()
                and (a.sharpe>b.sharpe).all() and (a.mean_delta_bps>b.mean_delta_bps).all())


def evaluate(phase):
    signal = study.calendar(phase)
    if phase=="validation":
        arms=["BASE",*POLICIES,*SIDES,*[s+"_"+m for s in SIDES for m in (*MODELS,"FUSION")]]
    else:
        arms=study.phase_arms(OUT,phase,POLICIES)
        lock=json.loads((OUT/"pure_lock.json").read_text())
        assert lock["validation_sha"]==sha(OUT/"validation_metrics.csv")
        for s,name in lock["selected"].items():
            arms.extend([s,name])
    frame,schedule,original,experts=prior.baskets(phase,signal)
    directory=prior.STANDARD/("validation" if phase=="validation" else "history")
    f,_=features(directory,signal.index)
    fits=json.loads((OUT/"fit.json").read_text())["fits"]
    for side in SIDES:
        for name in MODELS:
            f[side+"_"+name]=design(f,name)@fits[side]["betas"][name]
    if "FUSION_SWITCH" in arms:
        market_fit=json.loads((PARENT/"fit.json").read_text())
        local=prior.market_inputs(signal.index)
        p=pd.Series(prior.prob(prior.design(local,market_fit["scaling"]),market_fit["heads"]["PROB"]),index=signal.index)
        market=(1-p)*market_fit["down"]+p*market_fit["up"]
        r=prior.stock_ranks(directory,signal.index)
        premiums=pd.DataFrame(r.to_numpy()@np.asarray(market_fit["slopes"]).T,index=r.index)
    orders={a:{} for a in arms}
    trace=[]
    for day,g in frame.groupby("date"):
        rows=g.set_index("symbol")
        book={}
        current=f.xs(day) if day in f.index.get_level_values(0) else f.iloc[:0].droplevel(0)
        for s,side,cap,sgn in (("L","long",20,1),("S","short",10,-1)):
            book[s]={(sgn,n):1/cap for n in experts[day,side]}
            panel=current.loc[current.index.intersection(rows.index)]
            if s=="S":
                amount=rows.loc[panel.index,"amount"]
                eligible=amount.where(amount.gt(0)).rank(pct=True).gt(.6) & rows.loc[panel.index,"short_ok"]
                panel=panel[eligible]
            for m in MODELS:
                # The stock symbol is the sorted index, giving a stable tie-break.
                names=panel.sort_index()[s+"_"+m].sort_values(ascending=False,kind="stable").head(cap).index
                book[s+"_"+m]={(sgn,n):1/cap for n in names}
            book[s+"_FUSION"]=mix(book[s],book[s+"_FUND"])
        for a in arms:
            if a=="BASE":
                z=signal[day]
                side,cap,sgn=("long",20,1) if z>0 else ("short",10,-1)
                pos={} if pd.isna(z) else {(sgn,n):1/cap for n in original.get((day,side),[])[:cap]}
            elif a in book:
                pos=book[a]
            elif a.endswith("HALF"):
                key=a.split("_")[0]
                pos=mix(book["L_"+key],book["S_"+key])
            else:
                v=premiums.xs(day) if day in premiums.index.get_level_values(0) else premiums.iloc[:0].droplevel(0)
                expected={}
                for s,sign in (("L",1),("S",-1)):
                    positions=book[s+"_FUSION"]
                    names=[n for _,n in positions]
                    stock=v.reindex(names).fillna(0).to_numpy()
                    pred=market[day]+(1-p[day])*stock[:,0]+p[day]*stock[:,1]
                    interest=g.borrow_days.iloc[0]*.0835/365 if sign<0 else 0
                    expected[s]=float(np.array(list(positions.values()))@(sign*pred-interest))
                choice="L" if expected["L"]>=expected["S"] else "S"
                pos=book[choice+"_FUSION"]
                trace.append(dict(date=day,choice=choice,**expected))
            orders[a][day]=pos
    save(OUT/f"{phase}_signal.csv",lambda path:pd.DataFrame(trace).to_csv(path,index=False))
    pairs=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,pairs,lambda t,a:a in POLICIES and pure_gate(t,a,"BASE"),lambda t,a:pure_gate(t,a,"BASE"))
    path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(path,dtype={"period":str},float_precision="round_trip")
    selected={}
    for s in SIDES:
        eligible=[a for a in arms if a.startswith(s+"_") and pure_gate(t,a,s)]
        if eligible:
            curr=t[t.period.eq("all")].set_index(["arm","fee"]).cagr
            selected[s]=max(eligible,key=lambda a:(curr.loc[a]-curr.loc[s]).min())
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",
         dict(selected=selected,validation_sha=sha(OUT/"validation_metrics.csv"),metrics_sha=sha(path)))


def publish(attempt):
    src=PARENT/"source"
    files=[PARENT/"fit.json",RAW,FIN,prior.M6,prior.CONTEXT,prior.TRAIN/"weekly.parquet",prior.TRAIN/"labels.parquet",
           prior.TRAIN/"manifest.json",*(prior.PAIR/p/"full_L20.parquet" for p in ("validation","test")),
           *(prior.STANDARD/p/"weekly.parquet" for p in ("validation","history"))]
    study.publish("characteristic_books",attempt,Path(__file__),ROOT/"docs/research_20261203_characteristic_books_protocol.md",
                  [src/n for n in ("run_side_experts.py","run_cross_rank_expert.py","rank_risk_parent.py")],files,
                  {"preflight":["ready.json"],"train":["fit.json"],"validation":["selection.json","pure_lock.json","validation_metrics.csv"],
                   "history":["complete.json","pure_history.json"]},prerequisite="side_experts_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
