"""Reweight the two locked stock books from lagged stock-level lending activity and return tails."""
import io
import json
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests
from scipy.optimize import minimize

import run_specialist_refits as refit
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
ANCHOR = refit.ANCHOR
DAILY = ROOT/"data/akshare_580_daily/daily_raw/daily.parquet"
CAL = ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet"
UNIVERSE = prior.TRAIN/"universe.csv"
SSE = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
SZSE = "https://www.szse.cn/api/report/ShowReport"
COLS = ["finance_buy","short_sale","stock_loan"]
FACTORS = ["finance_flow","short_flow","days_to_cover","sale_to_balance"]
RULES = ("LOCATION","TAIL","MIX","FRICTION")
BLOCK = 32


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(name,data):
    save(OUT/name,lambda p:p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8"))


def number(value):
    return pd.to_numeric(str(value).replace(",",""),errors="coerce")


def packet(path,url,query,referer,check):
    if not path.exists():
        for i in range(5):
            try:
                r = requests.get(url,params=query,headers={"Referer":referer,"User-Agent":"Mozilla/5.0"},timeout=(6,23))
                r.raise_for_status()
                check(r.content)
                save(path,lambda p:p.write_bytes(r.content))
                break
            except (requests.RequestException,ValueError,KeyError,AssertionError,OSError,TypeError) as exc:
                if i==4:
                    raise RuntimeError(f"{path.name} failed data checks") from exc
                time.sleep(i+1)
    return path.read_bytes()


def sse_rows(raw,day):
    j = json.loads(raw)
    rows = j["result"]
    assert len(rows)==int(j["pageHelp"]["total"]) and rows
    assert all(r["opDate"]==day.strftime("%Y%m%d") for r in rows)
    frame = pd.DataFrame([(r["stockCode"]+".SS",number(r["rzmre"]),number(r["rqmcl"]),number(r["rqyl"])) for r in rows],
                         columns=["symbol",*COLS]).set_index("symbol")
    assert frame.index.is_unique
    return frame


def metadata(raw,day):
    j, = json.loads(raw)
    m = j["metadata"]
    current, = [v["defaultValue"] for v in m["conditions"] if v["name"]=="txtDate"]
    assert current==str(day.date()) and m["tabkey"]=="tab2" and int(m["recordcount"])>0
    assert j["data"] and len(j["data"])==min(20,int(m["recordcount"]))
    return m,j["data"]


def workbook(raw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Workbook contains no default style")
        book = openpyxl.load_workbook(io.BytesIO(raw),read_only=True,data_only=True)
    try:
        sheet = book.active
        sheet.reset_dimensions()
        rows = iter(sheet.values)
        header = next(rows)
        inds = [next(i for i,c in enumerate(header) if str(c).startswith(prefix)) for prefix in ("证券代码","融资买入额","融券卖出量","融券余量")]
        data = []
        for r in rows:
            code = str(r[inds[0]]).strip()
            if code.isdigit():
                data.append([code.zfill(6)+".SZ",*[number(r[i]) for i in inds[1:]]])
        f = pd.DataFrame(data,columns=["symbol",*COLS]).set_index("symbol")
        assert f.index.is_unique and len(f)>0
        return f
    finally:
        book.close()


def collect(day):
    root = OUT/"raw";tag = day.strftime("%Y%m%d")
    p,q,r = [root/(tag+s) for s in ("_sse.json","_sz_meta.json","_sz.xlsx")]
    params = {"isPagination":"true","tabType":"mxtype","detailsDate":tag,"stockCode":"","beginDate":"","endDate":"",
              "pageHelp.pageSize":5000,"pageHelp.pageNo":1}
    sh = sse_rows(packet(p,SSE,params,"https://www.sse.com.cn/",lambda b:sse_rows(b,day)),day)
    params = {"CATALOGID":"1837_xxpl","txtDate":str(day.date()),"tab2PAGENO":1,"TABKEY":"tab2"}
    referer = "https://www.szse.cn/disclosure/margin/margin/index.html"
    meta,first = metadata(packet(q,SZSE+"/data",dict(params,SHOWTYPE="JSON"),referer,lambda b:metadata(b,day)),day)
    def validate(raw):
        f = workbook(raw)
        assert len(f)==int(meta["recordcount"])
        for row in first:
            vals = f.loc[row["zqdm"]+".SZ"]
            for k,col,unit in zip(("jrrzmr","jrrjmc","jrrjyl"),COLS,(1e8,1e4,1e4)):
                rounded = number(row[k])
                if np.isfinite(rounded):
                    assert abs(float(vals[col])/unit-rounded)<=.01001,(tag,row["zqdm"],col)
        return f
    raw = packet(r,SZSE,dict(params,SHOWTYPE="xlsx"),referer,validate)
    sz = validate(raw)
    return pd.concat([sh,sz]).assign(quote=day),dict(date=tag,sh=len(sh),sz=len(sz),files={x.name:sha(x) for x in (p,q,r)})


def anchors():
    train = pd.DatetimeIndex(pd.read_parquet(prior.TRAIN/"sessions.parquet").date)
    train = train[(train>="2014-01-01")&(train<"2018")]
    days = train.union(study.calendar("validation").index).union(study.calendar("test").index).sort_values()
    m = pd.DatetimeIndex(pd.read_parquet(CAL).trade_date).sort_values()
    t = m.searchsorted(days,side="right")-1
    assert np.all(t>0)
    return pd.DataFrame({"date":days,"quote":m[t-1],"last_market":m[t]})


def preflight():
    ds = anchors()
    assert ds.quote.lt(ds.last_market).all() and ds.last_market.le(ds.date).all()
    assert (ds.date-ds.quote).dt.days.max()<=16
    assert np.isclose(number("1,200.01"),1200.01) and np.isnan(number("--"))
    q = np.array([.08,.04,.08])
    assert np.allclose(refit.allocate(q,np.zeros(3),q,.002),q)
    dump("ready.json",dict(days=len(ds),data_days=ds.quote.nunique(),lagged=True,fixed_books=sha(ANCHOR/"complete.json")))


def gather(ds):
    (OUT/"raw").mkdir(exist_ok=True)
    names = set(pd.read_csv(UNIVERSE).symbol)
    rows,receipts = [],[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for block,receipt in pool.map(collect,pd.DatetimeIndex(ds)):
            rows.append(block.loc[block.index.isin(names)].reset_index())
            receipts.append(receipt)
            if len(receipts)%8==0:
                print("both exchanges",len(receipts),"/",len(ds),flush=True)
    return pd.concat(rows,ignore_index=True),receipts


def reuse():
    old = ROOT/"outputs/stock_lending_risk_v1/a001/raw"
    expected = read(OUT/"manifest.json")["files"]
    (OUT/"raw").mkdir(exist_ok=True)
    retained = {}
    for p in sorted(old.glob("*")):
        if str(p) in expected:
            assert sha(p)==expected[str(p)]
            dst = OUT/"raw"/p.name
            save(dst,lambda t:shutil.copyfile(p,t))
            retained[p.name] = sha(dst)
    assert len(retained)>=677
    dump("retained.json",dict(files=retained))


def chunk(i):
    days = sorted(anchors().quote.unique())[i*BLOCK:(i+1)*BLOCK]
    tape,rows = gather(days)
    p = OUT/f"chunk{i:02d}.parquet"
    save(p,lambda t:tape.to_parquet(t,index=False))
    dump(f"chunk{i:02d}.json",dict(rows=rows,sha=sha(p)))


def build():
    a = anchors()
    ds = sorted(a.quote.unique())
    if (OUT/"retained.json").exists():
        pieces,receipts = [],[]
        for i in range((len(ds)+BLOCK-1)//BLOCK):
            meta = read(OUT/f"chunk{i:02d}.json")
            p = OUT/f"chunk{i:02d}.parquet"
            assert sha(p)==meta["sha"]
            pieces.append(pd.read_parquet(p))
            receipts.extend(meta["rows"])
        assert [r["date"] for r in receipts]==[pd.Timestamp(t).strftime("%Y%m%d") for t in ds]
        tape = pd.concat(pieces,ignore_index=True)
    else:
        tape,receipts = gather(ds)
    daily = pd.read_parquet(DAILY,columns=["date","symbol","volume","amount"],filters=[("date","in",ds)]).rename(columns={"date":"quote"})
    tape = tape.merge(daily,on=["quote","symbol"],how="inner",validate="one_to_one")
    tape = tape.dropna(subset=COLS)
    tape = tape[tape.volume.gt(0)&tape.amount.gt(0)&tape[COLS].ge(0).all(axis=1)].copy()
    tape["finance_flow"] = tape.finance_buy/tape.amount
    tape["short_flow"] = tape.short_sale/tape.volume
    tape["days_to_cover"] = tape.stock_loan/tape.volume
    tape["sale_to_balance"] = tape.short_sale/(tape.stock_loan+tape.short_sale+1)
    tape["venue"] = tape.symbol.str[-2:]
    for c in FACTORS:
        tape[c] = 2*tape.groupby(["quote","venue"])[c].rank(pct=True)-1
    f = a.merge(tape,on="quote",how="inner",validate="many_to_many")
    assert f.date.nunique()==len(a) and not f.duplicated(["date","symbol"]).any()
    path = OUT/"features.parquet"
    save(path,lambda p:f.to_parquet(p,index=False))
    dump("build.json",dict(receipts=receipts,rows=len(f),features=sha(path),first=str(f.date.min().date()),last=str(f.date.max().date())))


def design(f):
    x = f[FACTORS].to_numpy(float)
    return np.column_stack([np.ones(len(x)),x,np.maximum(x,0)])


def train_model(x,y,w,q):
    w = w/w.sum()
    def loss(b):
        u = y-x@b
        if q is None:
            val = np.where(abs(u)<=2,.5*u*u,2*abs(u)-2)
            grad = np.clip(u,-2,2)
        else:
            root = np.sqrt(u*u+.04**2)
            val = (q-.5)*u+.5*(root-.04)
            grad = q-.5+.5*u/root
        slopes = b.copy()
        slopes[0]=0
        return w@val+.02*(slopes@slopes),-x.T@(w*grad)+.04*slopes
    out = minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options=dict(ftol=1e-12,gtol=1e-8,maxiter=300))
    assert out.success and max(abs(out.jac))<1e-5
    return out.x.tolist()


def train():
    path = OUT/"features.parquet"
    assert sha(path)==read(OUT/"build.json")["features"]
    f = pd.read_parquet(path,filters=[("date","<",pd.Timestamp("2018-01-01"))])
    l = pd.read_parquet(prior.TRAIN/"labels.parquet",filters=[("date",">=",pd.Timestamp("2014-01-01")),("date","<",pd.Timestamp("2018"))])
    ok = l.valid & (l.decision_at<l.entry_at)&(l.entry_at<l.exit_at)&(l.exit_at<=l.label_available_at)&(l.label_available_at<pd.Timestamp("2018",tz="Asia/Shanghai"))
    inc = l[ok].copy()
    inc["y"] = np.expm1(inc.ret)*100
    f = f.merge(inc[["date","symbol","y","label_available_at"]],on=["date","symbol"],validate="one_to_one").dropna(subset=["y"])
    grp = f.groupby(["date","venue"]).y
    f = f[grp.transform("size")>=10].copy()
    f["y"] -= f.groupby(["date","venue"]).y.transform("mean")
    w = 1/f.groupby(["date","venue"]).y.transform("size").to_numpy()
    x,y = design(f),f.y.to_numpy()
    assert len(f)>10000 and f.date.nunique()>170
    models = {k:train_model(x,y,w,q) for k,q in (("location",None),("lower",.1),("upper",.9))}
    dump("fit.json",dict(models=models,rows=len(f),weeks=f.date.nunique(),last_label=str(f.label_available_at.max()),
                         venue_weeks=f.groupby(["date","venue"]).ngroups,feature_hash=sha(path)))


def evaluate(phase):
    import rank_risk_parent as metrics
    sig = study.calendar(phase)
    frame,schedule,orders = study.phase_inputs(phase,sig)
    if phase=="validation":
        sides={s:list(RULES) for s in ("L","S")}
    else:
        lock=read(OUT/"pure_lock.json")
        assert lock["metrics"]==sha(OUT/"validation_metrics.csv")
        sides={s:[a.split("_")[1],"FRICTION"] for s,a in lock["sides"].items()}
    plans={"BASE":{}}
    for d,z in sig.items():
        side,sg,cap=("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d]={} if pd.isna(z) else {(sg,n):1/cap for n in orders.get((d,side),[])[:cap]}
    trace=[]
    if sides:
        fit=read(OUT/"fit.json")
        path=OUT/"features.parquet"
        assert sha(path)==fit["feature_hash"]
        raw=pd.read_parquet(path,filters=[("date","in",sig.index.tolist())]).set_index(["date","symbol"])
    for side,rules in sides.items():
        sign=1 if side=="L" else -1
        base=pd.read_parquet(ANCHOR/f"{phase}_events.parquet",filters=[("arm","=",side)])
        groups={d:g.set_index("symbol").desired for d,g in base.groupby("date")}
        last={k:{} for k in rules}
        for a in [side,*[side+"_"+k for k in rules]]:
            plans[a]={}
        for d in sig.index:
            b=groups.get(d,pd.Series(dtype=float))
            plans[side][d]={(sign,n):v for n,v in b.items()}
            obs=raw.xs(d).reindex(b.index)
            has=obs[FACTORS].notna().all(1)&b.gt(0)
            z=obs.loc[has]
            if len(z):
                x=design(z)
                means=sign*(x@fit["models"]["location"])/100
                tails=sign*(x@fit["models"]["lower" if sign==1 else "upper"])/100
            for k in rules:
                weights=b.copy()
                if len(z)>=2:
                    alpha={"LOCATION":means,"TAIL":tails,"MIX":.5*(means+tails),"FRICTION":np.zeros(len(z))}[k]
                    prev=np.asarray([last[k].get(n,0.) for n in z.index])
                    weights.loc[has]=refit.allocate(b[has].to_numpy(),alpha,prev,.002)
                assert np.isclose(weights.sum(),b.sum(),atol=1e-12) and np.array_equal(weights[~has],b[~has])
                last[k]=weights.to_dict()
                plans[side+"_"+k][d]={(sign,n):v for n,v in weights.items()}
                trace.extend(dict(date=d,arm=side+"_"+k,symbol=n,covered=bool(has[n]),base=b[n],weight=v)
                             for n,v in weights.items())
        print("prepared",phase,side,flush=True)
    pairs=[]
    for a in plans:
        pair=study.ledger(OUT,phase,a,frame,schedule,plans[a])
        if a in sides:
            ref=pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",filters=[("arm","=",a)]).set_index(["date","fee"])
            actual=pair[0].set_index(["date","fee"])[refit.FIELDS]
            np.testing.assert_allclose(actual,ref.loc[actual.index,refit.FIELDS],rtol=0,atol=1e-12)
        pairs.append(pair)
    if trace:
        save(OUT/f"{phase}_weights.parquet",lambda p:pd.DataFrame(trace).to_parquet(p,index=False))
    study.finish(OUT,phase,list(plans),pairs,lambda t,a:False,lambda t,a:False)
    path=OUT/f"{phase}_metrics.csv"
    t=pd.read_csv(path,dtype={"period":str})
    full=t[t.period=="all"].set_index(["arm","fee"]).sort_index()
    sub=t[t.period=="through2025"].set_index(["arm","fee"]).sort_index()
    weeks=pd.concat([w for w,_ in pairs]);stats=[];wins={}
    for s,rules in sides.items():
        eligible=[]
        for k in rules:
            a=s+"_"+k
            if k!="FRICTION" and refit.characteristic.pure_gate(t,a,s) and (full.loc[a].mean_delta_bps>full.loc[s+"_FRICTION"].mean_delta_bps).all():
                if phase=="validation" or (sub.loc[a].cagr>sub.loc[s].cagr).all():
                    eligible.append(a)
            for fee,v in weeks.groupby("fee"):
                daily=v.pivot(index="date",columns="arm",values="net")
                stats.append(dict(arm=a,fee=fee,**metrics.paired(daily[a].to_numpy(),daily[s].to_numpy())))
        if eligible:
            wins[s]=max(eligible,key=lambda a:(full.loc[a].cagr-full.loc[s].cagr).min())
    result=pd.DataFrame(stats,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"])
    save(OUT/f"{phase}_pure_pairs.csv",lambda p:result.to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=wins,metrics=sha(path),pairs=sha(OUT/f"{phase}_pure_pairs.csv")))


def publish(attempt):
    src=ROOT/"outputs/specialist_refits_v1/a001/source"
    deps=[p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    inputs=[CAL,DAILY,UNIVERSE,prior.TRAIN/"labels.parquet",prior.TRAIN/"sessions.parquet",ANCHOR/"complete.json",
            *(ANCHOR/f"{ph}_{k}.parquet" for ph in ("validation","test") for k in ("weeks","events"))]
    start = {"preflight":["ready.json"]}
    if attempt=="a002":
        previous = ROOT/"outputs/stock_lending_risk_v1/a001"
        inputs.extend([previous/"manifest.json",previous/"ready.json",*[p for p in (previous/"raw").iterdir() if p.suffix in (".json",".xlsx")]])
        deps.append(ROOT/"docs/research_20261204_stock_lending_resume.md")
        start["reuse"] = ["retained.json"]
        slices = (anchors().quote.nunique()+BLOCK-1)//BLOCK
        start.update({f"chunk{i:02d}":[f"chunk{i:02d}.json",f"chunk{i:02d}.parquet"] for i in range(slices)})
    study.publish("stock_lending_risk",attempt,Path(__file__),ROOT/"docs/research_20261203_stock_lending_risk_protocol.md",
                  deps,inputs,{**start,"build":["build.json","features.parquet"],"train":["fit.json"],
                               "validation":["pure_lock.json","validation_weights.parquet"],"history":["complete.json","pure_history.json"]},
                  prerequisite="specialist_refits_a001_history")


if __name__=="__main__":
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    elif sys.argv[1].startswith("chunk"):
        chunk(int(sys.argv[1][5:]))
    else:
        {"preflight":preflight,"reuse":reuse,"build":build,"train":train,"validation":lambda:evaluate("validation"),
         "history":lambda:evaluate("test")}[sys.argv[1]]()
