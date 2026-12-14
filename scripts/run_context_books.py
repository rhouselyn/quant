"""Forecast each actual candidate basket from its own mature support examples."""
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.nn import functional as F

import hybrid_book_benchmark as bench
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
DAILY = ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
UNIV = prior.TRAIN/"universe.csv"
SLUG = "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
API = "https://www.kaggle.com/api/v1/datasets/"
ETFS = "SPY DIA QQQ IWM MDY XLB XLE XLF XLI XLK XLP XLU XLV XLY EWA EWC EWG EWH EWJ EWW EWU EWS EWT EWY".split()
MODES = ("LOCAL_KERNEL","TRANSFER_KERNEL","LOCAL_RIDGE","TRANSFER_RIDGE")
LAGS = 6+5*np.arange(24)
STEPS = 720


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8"))


def fetch(path,url,parse):
    if path.exists():
        return parse(path.read_bytes())
    for t in range(5):
        try:
            response = requests.get(url,timeout=(8,22))
            response.raise_for_status()
            value = parse(response.content)
            save(path,lambda p:p.write_bytes(response.content))
            return value
        except (requests.RequestException,ValueError,AssertionError) as exc:
            if t==4:
                raise RuntimeError(f"Cannot verify {path.name}") from exc
            time.sleep(t+1)


def bars(raw):
    f = pd.read_csv(io.BytesIO(raw),parse_dates=["Date"]).set_index("Date")
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert len(f)>800 and f.index.max()<=pd.Timestamp("2017-11-16")
    assert np.isfinite(f[["Open","Close"]]).all().all() and f[["Open","Close"]].min().min()>0
    return f


def acquire():
    raw = OUT/"raw"
    raw.mkdir(exist_ok=True)
    def metadata(b):
        j = json.loads(b)
        version, = [v for v in j["versions"] if v["versionNumber"]==3]
        assert version["creationDate"].startswith("2017-11-16")
        return version["creationDate"]
    created = fetch(raw/"metadata.json",API+"view/"+SLUG,metadata)
    def download(ticker):
        path = raw/(ticker+".csv")
        url = API+"download/"+SLUG+"/ETFs%2F"+ticker.lower()+".us.txt?datasetVersionNumber=3"
        f = fetch(path,url,bars)
        return dict(ticker=ticker,sha=sha(path),first=str(f.index.min().date()),last=str(f.index.max().date()),rows=len(f),url=url)
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(download,ETFS))
    dump("source_data.json",dict(version=3,created=created,metadata=sha(raw/"metadata.json"),files=receipts))


def series(op,cl):
    op,cl = np.asarray(op,float),np.asarray(cl,float)
    def mean(a):
        n = np.isfinite(a).sum(1)
        return np.where(n>=np.ceil(.8*a.shape[1]),np.nansum(a,1)/np.maximum(n,1),np.nan)
    daily = np.r_[np.nan,mean(100*(cl[1:]/cl[:-1]-1))]
    x = np.full((len(op),31),np.nan,dtype="float32")
    scale = np.full(len(op),np.nan,dtype="float32")
    wave = np.lib.stride_tricks.sliding_window_view(daily,30)
    vol = np.maximum(.2,wave.std(1)*np.sqrt(5))
    x[29:,:30] = np.clip(wave/(vol[:,None]/np.sqrt(5)),-6,6)
    x[29:,30] = np.clip(np.log(vol),-3,4)
    scale[29:] = vol
    y = np.full(len(op),np.nan,dtype="float32")
    y[:-6] = mean(100*(op[6:]/op[1:-5]-1))
    return x,scale,y


def episode(source,i):
    x,vol,y = source
    support = i-LAGS
    ok = (support>=0)&np.isfinite(y[support])&np.isfinite(x[support]).all(1)
    if not np.isfinite(x[i]).all() or ok.sum()<12:
        return None
    ids = support.clip(min=0)
    features = np.concatenate([x[i:i+1],np.where(ok[:,None],x[ids],0)],axis=0)
    response = np.where(ok,np.clip(y[ids]/vol[ids],-5,5),0)
    return features,response,ok


class ContextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(nn.Linear(31,48),nn.SiLU(),nn.Linear(48,12))

    def forward(self,x,y,mask,ridge):
        h = F.normalize(self.path(x),dim=-1)
        query,keys = h[:,0],h[:,1:]
        if ridge:
            count = mask.sum(1,keepdim=True)
            avg = (keys*mask[:,:,None]).sum(1)/count
            design = (keys-avg[:,None])*mask[:,:,None]
            gram = design.transpose(1,2)@design+.5*torch.eye(keys.shape[-1],device=x.device)
            beta = torch.linalg.solve(gram,(query-avg).unsqueeze(-1))
            weights = mask/count+(design@beta).squeeze(-1)
        else:
            score = (keys*query[:,None]).sum(-1)/.2
            weights = score.masked_fill(~mask,-torch.inf).softmax(-1)
        return (weights*y).sum(-1),weights


def prices(end):
    f = pd.read_parquet(DAILY,columns=["date","symbol","open","close"],filters=[("date","<=",pd.Timestamp(end))])
    f = f.set_index(["date","symbol"])
    op,cl = [f[k].unstack().sort_index().where(lambda g:g>0) for k in ("open","close")]
    assert op.index.equals(cl.index) and op.columns.equals(cl.columns)
    return op,cl


def bank():
    assets = []
    op,cl = prices("2017-12-31")
    industry = pd.read_csv(UNIV).set_index("symbol").industry_id
    for label,sub in industry.groupby(industry):
        assets.append(("CN"+str(label),series(op[sub.index],cl[sub.index])))
    n_local = len(assets)
    receipts = bench.read(OUT/"source_data.json")
    for v in receipts["files"]:
        path = OUT/"raw"/(v["ticker"]+".csv")
        assert sha(path)==v["sha"]
        f = bars(path.read_bytes())
        assets.append((v["ticker"],series(f[["Open"]],f[["Close"]])))
    rows = []
    for name,s in assets:
        x,scale,y = s
        valid = np.isfinite(x).all(1)&np.isfinite(y)
        candidates = np.flatnonzero(valid & (np.arange(len(y))>=29+LAGS.max()))
        good = candidates[valid[candidates[:,None]-LAGS].sum(1)>=12]
        if len(good)>100:
            rows.append((name,s,good))
    n_local = sum(name.startswith("CN") for name,_,_ in rows)
    assert n_local>=6 and len(rows)-n_local==len(ETFS)
    return rows,n_local


def preflight():
    rng = np.random.default_rng(42)
    a = np.exp(np.cumsum(rng.normal(0,.02,(330,5)),axis=0))
    cutoff = 252
    first = episode(series(a,a*1.01),cutoff)
    second = episode(series(a[:cutoff+1],a[:cutoff+1]*1.01),cutoff)
    for left,right in zip(first,second):
        np.testing.assert_array_equal(left,right)
    net = ContextModel()
    x,y,m = [torch.tensor(a[None]) for a in first]
    perm = torch.randperm(len(LAGS))
    for ridge in (False,True):
        score,w = net(x,y,m,ridge)
        moved,_ = net(torch.cat([x[:,:1],x[:,1:][:,perm]],1),y[:,perm],m[:,perm],ridge)
        torch.testing.assert_close(score,moved)
        torch.testing.assert_close(w.sum(1),torch.ones(1))
    dump("ready.json",dict(support_ends_before_decision=True,permutation=True,unit_sum=True))


def train(mode):
    assets,n_local = bank()
    torch.manual_seed(42)
    net = ContextModel()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    path = OUT/(mode+".pt")
    start = 0
    if path.exists():
        cp = torch.load(path,weights_only=True)
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        start = cp["step"]
    for t in range(start,STEPS):
        rng = np.random.default_rng(42000+t)
        examples,targets = [],[]
        for k in range(32):
            external = mode.startswith("TRANSFER") and k%2==1
            a = rng.integers(n_local,len(assets)) if external else rng.integers(n_local)
            _,s,idx = assets[a]
            i = int(rng.choice(idx))
            examples.append(episode(s,i))
            targets.append(s[2][i]/s[1][i])
        x,y,m = [torch.from_numpy(np.stack(v)) for v in zip(*examples)]
        pred,_ = net(x,y,m,mode.endswith("RIDGE"))
        loss = F.huber_loss(pred,torch.tensor(targets),delta=1.5)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5)
        opt.step()
        if (t+1)%120==0:
            save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=t+1),p))
            print(mode,t+1,loss.item(),flush=True)
    dump(mode+".json",dict(steps=STEPS,weights=sha(path),inputs={name:len(ix) for name,_,ix in assets},
                           local_series=n_local,external_series=len(assets)-n_local if mode.startswith("TRANSFER") else 0))


def evaluate(phase):
    arms = ["BASE",*MODES] if phase=="validation" else study.phase_arms(OUT,phase,MODES)
    pairs = [bench.control(phase)]
    if len(arms)>1:
        days = pd.DatetimeIndex(pairs[0][0].date.unique()).sort_values()
        frame,schedule,_ = study.phase_inputs(phase,pd.Series(0.,index=days))
        op,cl = prices(days.max())
        path = bench.BENCH/f"{phase}_orders.parquet"
        assert sha(path)==bench.read(bench.BENCH/(phase+".json"))["files"][path.name]
        books = pd.read_parquet(path)
        examples = {}
        for (day,side),g in books.groupby(["date","side"]):
            if len(g)!=(20 if side==1 else 10):
                continue
            j = cl.index.searchsorted(day,side="right")
            begin = max(0,j-180)
            names = g.symbol
            s = series(op.iloc[begin:j][names],cl.iloc[begin:j][names])
            i = j-begin-1
            v = episode(s,i) if i>=LAGS.max() else None
            if v is not None:
                examples[day,side] = (v,s,i,cl.index[begin:j],list(names))
        fits = bench.read(OUT/"fit.json")
        decision,supports = [],[]
        for arm in arms[1:]:
            net = ContextModel().eval()
            path = OUT/(arm+".pt")
            assert sha(path)==fits[arm]["weights"]
            net.load_state_dict(torch.load(path,weights_only=True)["net"])
            plans = {day:{} for day in days}
            for j,day in enumerate(days):
                if any((day,k) not in examples for k in (1,-1)):
                    continue
                scores = []
                for side in (1,-1):
                    (x,y,m),s,i,datevec,names = examples[day,side]
                    with torch.no_grad():
                        pred,w = net(*[torch.from_numpy(v[None]) for v in (x,y,m)],arm.endswith("RIDGE"))
                    value = float(pred)*s[1][i]
                    scores.append(value)
                    for lag,weight,label,ok in zip(LAGS,w[0].numpy(),y,m):
                        if ok:
                            o = i-lag
                            assert datevec[o+6]<=day
                            supports.append((day,arm,side,datevec[o],datevec[o+6],float(weight),float(label),
                                             float(s[1][i]),float(s[2][o]),float(s[1][o])))
                row = schedule.iloc[j]
                carry = 100*.0835*(row.exit_at-row.entry_at).days/365
                long,short = scores[0],-scores[1]-carry
                side = 1 if long>=short else -1
                selected = examples[day,side][-1]
                plans[day] = {(side,n):1/len(selected) for n in selected}
                decision.append(dict(date=day,arm=arm,long_pct=float(long),short_pct=float(short),carry_pct=carry,side=side))
            pairs.append(study.ledger(OUT,phase,arm,frame,schedule,plans))
        columns = ["date","arm","side","support_origin","support_exit","weight","scaled_response","query_scale","support_return_pct","support_scale"]
        save(OUT/f"{phase}_support.parquet",lambda p:pd.DataFrame(supports,columns=columns).to_parquet(p,index=False))
        save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(decision).to_csv(p,index=False))
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish():
    inputs = [DAILY,UNIV]
    for ph in ("validation","test"):
        receipt = bench.BENCH/(ph+".json")
        inputs += [receipt,*[bench.BENCH/n for n in bench.read(receipt)["files"]]]
    deps = [ROOT/"scripts"/n for n in ("hybrid_book_benchmark.py","run_side_experts.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    steps = {"preflight":["ready.json"],"acquire":["source_data.json"],**{m:[m+".json",m+".pt"] for m in MODES},
             "lock":["fit.json"],"validation":["selection.json","validation_support.parquet"],"history":["complete.json","test_metrics.csv"]}
    study.publish("context_books","a001",Path(__file__),ROOT/"docs/research_20261204_context_books_protocol.md",deps,inputs,steps,
                  prerequisite="hybrid_benchmark_a001_test")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a = sys.argv[1]
    if a in MODES:
        train(a)
    elif a=="lock":
        dump("fit.json",{m:bench.read(OUT/(m+".json")) for m in MODES})
    elif a in ("validation","history"):
        evaluate("test" if a=="history" else a)
    else:
        {"preflight":preflight,"acquire":acquire,"publish":publish}[a]()
