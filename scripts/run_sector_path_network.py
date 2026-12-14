"""Forecast the overnight and intraday contributions of each equity industry."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import hybrid_book_benchmark as bench
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
TAPE = ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
UNIV = prior.TRAIN/"universe.csv"
MODES = ("LOCAL","HYPER","SPLIT")
ARMS = (*MODES,"SPLIT_SIGNED","SPLIT_BOTH")
WINDOW = 20


def dump(name,data):
    save(OUT/name,lambda p:p.write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf8"))


def cash_parts(op,cl):
    # Every contribution is measured in the same initial capital.
    o = np.lib.stride_tricks.sliding_window_view(op,7,axis=0)
    c = np.lib.stride_tricks.sliding_window_view(cl,7,axis=0)
    start = o[:,:,1]
    intra = (c[:,:,1:6]-o[:,:,1:6]).sum(-1)/start
    night = (o[:,:,2:7]-c[:,:,1:6]).sum(-1)/start
    use = np.isfinite(intra)&np.isfinite(night)
    np.testing.assert_allclose((night+intra)[use],(o[:,:,-1]/start-1)[use],atol=1e-12,rtol=1e-12)
    return np.stack([np.where(use,night,np.nan),np.where(use,intra,np.nan)],axis=-1)*100


def groups(values,assignment):
    shape = values.shape
    block = values.reshape(shape[0],len(assignment),-1)
    result,counts = [],[]
    for k in np.unique(assignment):
        rows = block[:,assignment==k,:]
        n = np.isfinite(rows).sum(1)
        result.append(np.nansum(rows,axis=1)/np.maximum(n,1))
        counts.append(n)
    return np.stack(result,axis=1),np.stack(counts,axis=1)


def data(end,labels=False):
    base = pd.read_csv(UNIV).set_index("symbol").sort_index()
    f = pd.read_parquet(TAPE,columns=["date","symbol","open","high","low","close","volume"],
                        filters=[("date","<=",pd.Timestamp(end))]).set_index(["date","symbol"])
    assert f.index.is_unique
    dates = pd.DatetimeIndex(f.index.get_level_values(0).unique()).sort_values()
    def field(k):
        a = f[k].unstack().reindex(index=dates,columns=base.index).to_numpy(float)
        return np.where(a>0,a,np.nan)
    op,hi,lo,cl,vol = [field(k) for k in ("open","high","low","close","volume")]
    prev = np.roll(cl,1,axis=0)
    prev[0] = np.nan
    with np.errstate(invalid="ignore",divide="ignore"):
        on,inside = 100*np.log(op/prev),100*np.log(cl/op)
        ret = on+inside
        vmean = pd.DataFrame(vol).rolling(20,min_periods=10).mean().to_numpy()
        channels = [on,inside,abs(on),abs(inside),100*np.log(hi/lo),np.log(vol/vmean),
                    np.where(np.isfinite(ret),np.sign(ret),np.nan)]
        a,n = groups(np.stack(channels,axis=-1).clip(-15,15),base.industry_id.to_numpy())
    seen = n.min(-1)>=3
    a = np.concatenate([np.where(seen[:,:,None],a,0.),seen[:,:,None]],axis=-1)
    x = torch.from_numpy(a.astype("float32")).unfold(0,WINDOW,1).permute(0,1,3,2)
    d = dates[WINDOW-1:]
    live = torch.from_numpy(seen[WINDOW-1:])
    ids = pd.Series(np.searchsorted(np.unique(base.industry_id),base.industry_id),index=base.index)
    if not labels:
        return d,x,live,ids
    y,n = groups(cash_parts(op,cl),base.industry_id.to_numpy())
    y,n = y[WINDOW-1:],n[WINDOW-1:]
    valid = live[:-6] & torch.from_numpy(n.min(-1)>=3)
    use = valid.sum(1)>=10
    assert dates[-1]<pd.Timestamp("2018") and use.sum()>2500
    return d[:-6][use.numpy()],x[:-6][use],live[:-6][use],torch.from_numpy(y.astype("float32"))[use],valid[use],dates[-1]


class SectorNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        self.temporal = nn.Sequential(nn.Conv1d(8,24,5),nn.SiLU(),nn.Conv1d(24,24,3),nn.SiLU())
        self.assign = nn.Linear(24,4)
        self.merge = nn.Linear(24,24,bias=False)
        channels = 2 if mode=="SPLIT" else 1
        self.market = nn.Linear(24,channels)
        self.local = nn.Linear(24,channels)

    def forward(self,x,live):
        b,n,_,_ = x.shape
        h = self.temporal(x.flatten(0,1).transpose(1,2)).mean(-1).reshape(b,n,24)
        mask = live.unsqueeze(-1)
        total = mask.sum(1).clamp_min(1)
        center = (h*mask).sum(1)/total
        res = h-center[:,None]
        edges = self.assign(res).softmax(-1)*mask
        if self.mode!="LOCAL":
            states = edges.transpose(1,2)@res/edges.sum(1).unsqueeze(-1).clamp_min(1e-6)
            res = res+self.merge(edges@states).tanh()
        rel = self.local(res)
        rel = rel-(rel*mask).sum(1,keepdim=True)/total[:,None]
        market = self.market(center)
        return market[:,None]+rel,market,edges


def preflight():
    rng = np.random.default_rng(42)
    price = np.exp(np.cumsum(rng.normal(0,.02,(35,12)),axis=0))
    parts = cash_parts(price,price*1.01)
    np.testing.assert_allclose(parts.sum(-1),100*(price[6:]/price[1:-5]-1))
    x = torch.randn(3,9,20,8)
    mask = torch.rand(3,9)>.15
    perm = torch.randperm(9)
    for mode in MODES:
        net = SectorNet(mode)
        v,m,_ = net(x,mask)
        torch.testing.assert_close((v*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),m)
        torch.testing.assert_close(net(x[:,perm],mask[:,perm])[0],v[:,perm])
    dump("ready.json",dict(attribution_identity=True,permutation=True,window=20))


def train(mode):
    d,x,live,y,valid,last = data("2017-12-31",True)
    torch.manual_seed(42)
    net = SectorNet(mode)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    path = OUT/(mode+".pt")
    start = 0
    if path.exists():
        ck = torch.load(path,weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    draws = np.random.default_rng(42).integers(0,len(d),size=(720,16))
    for t in range(start,len(draws)):
        ix = draws[t]
        pred,market,_ = net(x[ix],live[ix])
        target = y[ix] if mode=="SPLIT" else y[ix].sum(-1,keepdim=True)
        mask = valid[ix].unsqueeze(-1)
        center = (target*mask).sum(1)/mask.sum(1).clamp_min(1)
        local = F.huber_loss(pred-market[:,None],target-center[:,None],delta=2.,reduction="none")
        loss = ((local*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()+F.huber_loss(market,center,delta=3.)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5)
        opt.step()
        if (t+1)%90==0:
            save(path,lambda p:torch.save(dict(step=t+1,net=net.state_dict(),opt=opt.state_dict()),p))
            print(mode,t+1,loss.item(),flush=True)
    dump(mode+".json",dict(weights=sha(path),steps=720,dates=len(d),industry_days=int(valid.sum()),
                           first=str(d.min().date()),last_origin=str(d.max().date()),latest_label_by=str(last.date())))


def evaluate(phase):
    arms = ["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    pairs = [bench.control(phase)]
    if len(arms)>1:
        days = pd.DatetimeIndex(pairs[0][0].date.unique()).sort_values()
        frame,schedule,ranks = study.phase_inputs(phase,pd.Series(0.,index=days))
        d,x,live,ids = data(days.max())
        cash = pd.read_parquet(bench.BENCH/f"{phase}_orders.parquet").sort_values("rank")
        roster = {(dt,s):g.symbol.tolist() for (dt,s),g in cash.groupby(["date","side"])}
        raw = pd.read_parquet(bench.B0/phase/"direct/L20.parquet",columns=["date","symbol","score_long","score_short"])
        longs = {dt:g.sort_values(["score_long","symbol"],ascending=[False,True]).symbol.to_list()[:100]
                 for dt,g in raw.dropna().groupby("date")}
        pathrows,logs = [],[]
        models = bench.read(OUT/"fit.json")
        for arm in arms[1:]:
            mode = arm.split("_")[0]
            path = OUT/(mode+".pt")
            assert sha(path)==models[mode]["weights"]
            net = SectorNet(mode).eval()
            net.load_state_dict(torch.load(path,weights_only=True)["net"])
            plans = {day:{} for day in days}
            for i,day in enumerate(days):
                j = d.searchsorted(day,side="right")-1
                if j<0 or (day-d[j]).days>7 or live[j].sum()<10:
                    continue
                with torch.no_grad():
                    pred,market,edges = net(x[j:j+1],live[j:j+1])
                values = pred[0].sum(-1).numpy()
                seen = live[j].numpy()
                expected = pd.Series(np.where(seen,values,np.nan)[ids.to_numpy()],index=ids.index)
                row = schedule.iloc[i]
                carry = .0835*100*(row.exit_at-row.entry_at).days/365
                if arm==mode:
                    ls,ss = [roster.get((day,side),[]) for side in (1,-1)]
                    if len(ls)!=20 or len(ss)!=10 or expected.reindex(ls+ss).isna().any():
                        continue
                else:
                    ls = [s for s in longs.get(day,[]) if expected[s]>0][:20]
                    ss = [s for s in ranks.get((day,"short"),[])[:50] if expected[s]<-carry][:10]
                lv = expected.reindex(ls).sum()/20
                sv = -(expected.reindex(ss).sum()+len(ss)*carry)/10
                if arm=="SPLIT_BOTH":
                    pos = np.maximum([lv,sv],0.)
                    wl,ws = pos/pos.sum() if pos.sum()>0 else (0.,0.)
                else:
                    wl,ws = (1.,0.) if lv>=sv else (0.,1.)
                    if arm=="SPLIT_SIGNED" and max(lv,sv)<=0:
                        wl,ws = 0.,0.
                # Net a stock appearing in both legs before charging turnover.
                joint = pd.Series(wl/20,index=ls,dtype=float).subtract(pd.Series(ws/10,index=ss,dtype=float),fill_value=0.)
                plans[day] = {(1 if v>0 else -1,s):abs(v) for s,v in joint.items() if abs(v)>1e-12}
                logs.append(dict(date=day,source_day=d[j],arm=arm,long_pct=lv,short_pct=sv,borrow_pct=carry,
                                 long_share=wl,short_share=ws,long_count=len(ls),short_count=len(ss)))
                for k in np.flatnonzero(seen):
                    forecast = pred[0,k].tolist()
                    intra = forecast[1] if mode=="SPLIT" else np.nan
                    pathrows.append((day,arm,k,forecast[0],intra,*edges[0,k].tolist()))
            pairs.append(study.ledger(OUT,phase,arm,frame,schedule,plans))
        cols = ["date","arm","industry_index","total_or_overnight_pct","intraday_pct","edge0","edge1","edge2","edge3"]
        save(OUT/f"{phase}_industries.parquet",lambda p:pd.DataFrame(pathrows,columns=cols).to_parquet(p,index=False))
        save(OUT/f"{phase}_decisions.csv",lambda p:pd.DataFrame(logs).to_csv(p,index=False))
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish():
    files = [TAPE,UNIV,bench.BENCH/"manifest.json"]
    for phase in ("validation","test"):
        receipt = bench.BENCH/(phase+".json")
        files += [receipt,*[bench.BENCH/n for n in bench.read(receipt)["files"]],bench.B0/phase/"direct/L20.parquet"]
    deps = [ROOT/"scripts"/n for n in ("hybrid_book_benchmark.py","run_side_experts.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    steps = {"preflight":["ready.json"],**{m:[m+".json",m+".pt"] for m in MODES},"lock":["fit.json"],
             "validation":["selection.json","validation_industries.parquet"],"history":["complete.json","test_metrics.csv"]}
    study.publish("sector_path_network","a001",Path(__file__),ROOT/"docs/research_20261204_sector_path_network_protocol.md",
                  deps,files,steps,prerequisite="hybrid_benchmark_a001_test")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action = sys.argv[1]
    if action in MODES:
        train(action)
    elif action=="lock":
        dump("fit.json",{m:bench.read(OUT/(m+".json")) for m in MODES})
    elif action in ("validation","history"):
        evaluate("test" if action=="history" else action)
    else:
        {"preflight":preflight,"publish":publish}[action]()
