"""Predict the favorable and adverse tails of stock styles for separate long and short accounts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
RAW = ROOT/"data/akshare_580_daily/daily_raw/daily.parquet"
ADJ = ROOT/"data/akshare_580_daily/daily_hfq/daily.parquet"
B0 = ROOT/"outputs/linear_seed_ensemble_v1/orders"
MODES = ("MEAN","TAIL","MASKTAIL")
SEEDS = (42,43)
RULES = ("MIX","SIZE","MEAN","TAIL","MASKTAIL","UNION")
CUTOFF = np.datetime64("2018-01-01")
WINDOW = 60


def bins(values,groups):
    flat = np.asarray(groups).ravel()
    n,k = groups.shape
    index = (np.broadcast_to(np.arange(n)[:,None]*15,(n,k)).ravel()+flat)
    vals = values.ravel()
    ok = (flat>=0)&np.isfinite(vals)
    counts = np.bincount(index[ok],minlength=n*15).reshape(n,15)
    sums = np.bincount(index[ok],weights=vals[ok],minlength=n*15).reshape(n,15)
    return np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0),counts


def prepare(end):
    def get(path,cols):
        f = pd.read_parquet(path,columns=["date","symbol",*cols],filters=[("date","<=",pd.Timestamp(end))]).set_index(["date","symbol"])
        assert f.index.is_unique
        return {c:f[c].unstack("symbol") for c in cols}
    adj = get(ADJ,["open","high","low","close"])
    raw = get(RAW,["close","outstanding_share","amount","turnover","volume"])
    cl = adj["close"]
    dates,syms = cl.index,cl.columns
    assert all(v.index.equals(dates) and v.columns.equals(syms) for v in [*raw.values(),*adj.values()])
    r = cl.pct_change(fill_method=None)
    amt = raw["amount"].where(raw["amount"]>0)
    risk = (r.abs()/(amt/1e8)).rolling(20,min_periods=12).mean()
    cap = (raw["close"]*raw["outstanding_share"]).where((raw["volume"]>0)&risk.notna())
    size = np.ceil(5*cap.rank(pct=True,method="first",axis=1))-1
    style = np.full(cl.shape,-1,dtype=np.int16)
    for j in range(5):
        ill = risk.where(size.eq(j))
        g = (np.ceil(3*ill.rank(pct=True,method="first",axis=1))-1).to_numpy()
        ok = np.isfinite(g)
        style[ok] = j*3+g[ok].astype("int16")
    lag = np.roll(style,1,axis=0)
    lag[0] = -1
    op = adj["open"]
    channels = [100*r,100*(op/cl.shift()-1),100*(cl/op-1),100*(adj["high"]/adj["low"]-1),
                100*r.abs(),np.sign(r),100*raw["turnover"]]
    f = []
    for c in channels:
        v,count = bins(c.clip(-25,25).to_numpy(),lag)
        f.append(np.where(count>=3,v,0))
    f.append((count>=3).astype(float))
    features = np.stack(f,axis=-1).astype("float32")
    return dates,syms,op.to_numpy(),style,features


def build():
    dates,syms,op,style,features = prepare("2026-10-09")
    n = int((dates<pd.Timestamp("2018")).sum())
    future = 100*(op[6:n]/op[1:n-5]-1)
    up,count = bins(np.maximum(future,0),style[:n-6])
    down,_ = bins(np.maximum(-future,0),style[:n-6])
    y = np.stack([up,down],axis=-1).astype("float32")
    valid = count>=3
    # Exact equality checks the two components against direct arithmetic returns.
    mu,_ = bins(future,style[:n-6])
    np.testing.assert_allclose((up-down)[valid],mu[valid],rtol=0,atol=1e-12)
    p = OUT/"panel.npz"
    def save_npz(tmp):
        with tmp.open("wb") as handle:
            np.savez_compressed(handle,dates=dates.to_numpy(),syms=np.asarray(syms,dtype="U16"),style=style,x=features,y=y,valid=valid)
    save(p,save_npz)
    pure.dump(OUT/"data.json",dict(panel=sha(p),symbols=len(syms),days=len(dates),training_last_exit=str(dates[n-1].date()),
                                   training_labels=int(valid.sum()),training_days=int((valid.sum(1)>=10).sum())))


class StyleTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(5*8,64)
        self.time = nn.Parameter(torch.randn(12,64)*.02)
        self.size = nn.Embedding(5,64)
        self.liquidity = nn.Embedding(3,64)
        self.mask = nn.Parameter(torch.zeros(64))
        def layer():
            return nn.TransformerEncoderLayer(64,4,192,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.temporal = nn.TransformerEncoder(layer(),2,enable_nested_tensor=False)
        self.cross = layer()
        self.norm = nn.LayerNorm(64)
        self.reconstruct = nn.Linear(64,8)
        self.payoff = nn.Linear(64,2)

    def forward(self,x,mask=None):
        b,t,k,c = x.shape
        patches = x.permute(0,2,1,3).reshape(b,k,12,5*c)
        tokens = self.patch(patches)
        if mask is not None:
            tokens = torch.where(mask[:,:,:,None],self.mask,tokens)
        i = torch.arange(k,device=x.device)
        tokens = tokens+self.time+self.size(i//3)[None,:,None]+self.liquidity(i%3)[None,:,None]
        h = self.temporal(tokens.reshape(b*k,12,64)).reshape(b,k,12,64)
        cross = self.cross(h[:,:,-1])
        return self.payoff(self.norm(cross)),self.reconstruct(h+cross[:,:,None]),patches.reshape(b,k,12,5,8).mean(-2)


def load_panel():
    path = OUT/"panel.npz"
    assert sha(path)==pure.read(OUT/"data.json")["panel"]
    with np.load(path) as f:
        return {k:f[k] for k in f.files}


def scales(panel):
    d,x = panel["dates"],panel["x"]
    train = x[d<CUTOFF]
    sample = train[train[:,:,-1]>0]
    lo,med,hi = np.percentile(sample,[25,50,75],axis=0)
    med[-1],lo[-1],hi[-1]=0.,0.,1.
    return med.astype("float32"),np.maximum(hi-lo,.1).astype("float32")


def standardized(panel):
    med,scale = scales(panel)
    return torch.from_numpy(np.where(panel["x"][:,:,-1:]>.5,np.clip((panel["x"]-med)/scale,-5,5),0.).astype("float32"))


def train(mode,seed):
    data = load_panel()
    x = standardized(data)
    y = torch.from_numpy(data["y"]); ok = torch.from_numpy(data["valid"])
    valid = np.flatnonzero((data["valid"].sum(1)>=10)&(np.arange(len(y))>=WINDOW-1))
    assert len(valid)>2500 and data["dates"][valid[-1]+6]<CUTOFF
    torch.manual_seed(seed)
    net = StyleTransformer()
    if mode=="MASKTAIL":
        pre = OUT/f"PRE{seed}.pt"
        assert sha(pre)==pure.read(OUT/f"PRE{seed}.json")["weights"]
        net.load_state_dict(torch.load(pre,weights_only=True)["net"])
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.02)
    path = OUT/f"{mode}{seed}.pt"
    start = 0
    if path.exists():
        ck = torch.load(path,weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);start=ck["step"]
    steps = 360 if mode=="PRE" else 420
    sequence = np.random.default_rng(seed).choice(valid,size=(steps,6))
    for t in range(start,steps):
        ix = sequence[t]
        history = x[ix[:,None]+np.arange(-WINDOW+1,1)]
        mask = None
        if mode=="PRE":
            mask = torch.from_numpy(np.random.default_rng(seed*1000+t).random((len(ix),15,12))<.30)
        output,recon,target = net(history,mask)
        if mode=="PRE":
            usable = mask & (target[:,:,:,-1]>.5)
            loss = F.huber_loss(recon[usable],target[usable],delta=1.)
        else:
            obs = ok[ix]
            pred = output[:,:,:1] if mode=="MEAN" else F.softplus(output)
            actual = (y[ix,:,:1]-y[ix,:,1:]) if mode=="MEAN" else y[ix]
            pavg = (pred*obs[:,:,None]).sum(1,keepdim=True)/obs.sum(1)[:,None,None]
            yavg = (actual*obs[:,:,None]).sum(1,keepdim=True)/obs.sum(1)[:,None,None]
            rel = F.huber_loss((pred-pavg)[obs],(actual-yavg)[obs],delta=1.)
            loss = rel+.20*F.huber_loss(pavg,yavg,delta=2.)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if (t+1)%60==0:
            save(path,lambda p:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=t+1),p))
            print(mode,seed,t+1,loss.item(),flush=True)
    pure.dump(OUT/f"{mode}{seed}.json",dict(weights=sha(path),seed=seed,steps=steps,parameters=sum(p.numel() for p in net.parameters())))


def by_style(data,days,kind):
    d = pd.DatetimeIndex(data["dates"])
    ix = d.searchsorted(days,side="right")-1
    assert min(ix)>=WINDOW-1 and max((days-d[ix]).days)<=10
    x = standardized(data)
    models = pure.read(OUT/"fit.json")
    total = []
    for seed in SEEDS:
        key = kind+str(seed);path = OUT/(key+".pt")
        assert sha(path)==models[key]["weights"]
        net = StyleTransformer().eval()
        net.load_state_dict(torch.load(path,weights_only=True)["net"])
        results = []
        with torch.no_grad():
            for batch in np.array_split(ix,max(1,len(ix)//8)):
                outcome = net(x[batch[:,None]+np.arange(-WINDOW+1,1)])[0]
                results.append((outcome[:,:,:1] if kind=="MEAN" else F.softplus(outcome)).numpy())
        total.append(np.concatenate(results))
    return np.mean(total,axis=0),data["style"][ix]


def tilt(base,group,score):
    if not base:
        return {}
    b = pd.Series(base,dtype=float)
    bucket = group.reindex(b.index)
    known = bucket.notna()&bucket.ge(0)
    if known.sum()<2:
        return base.copy()
    tilt = b[known]*(1+score[bucket[known].astype(int)]*.5)
    b.loc[known] = tilt*b[known].sum()/tilt.sum()
    return b.to_dict()


def evaluate(phase):
    selected = pure.requested(OUT,phase,RULES)
    reference = {s:pure.incumbent(phase,s) for s in selected}
    days = pd.DatetimeIndex(reference["L"][0].date.unique()).sort_values()
    by_side = {s:[v] for s,v in reference.items()}
    if any(selected.values()):
        data = load_panel()
        frame,schedule,p6 = study.phase_inputs(phase,pd.Series(0.,index=days))
        long = pd.read_parquet(B0/phase/"direct/L20.parquet",columns=["date","symbol","score_long","score_short"]).dropna()
        alternative = {(d,"L"):g.sort_values(["score_long","symbol"],ascending=[False,True]).symbol.head(20).to_list() for d,g in long.groupby("date")}
        alternative.update({(d,"S"):p6.get((d,"short"),[])[:10] for d in days})
        vars_ = {k for ks in selected.values() for k in ks}
        modes = {("MASKTAIL" if k=="UNION" else k) for k in vars_ if k not in ("MIX","SIZE")}
        forecasts = {k:by_style(data,days,k) for k in sorted(modes)}
        ix = pd.DatetimeIndex(data["dates"]).searchsorted(days,side="right")-1
        style = data["style"][ix]
        outputs,stock_rows = [],[]
        for s,ks in selected.items():
            sign,cap = (1,20) if s=="L" else (-1,10)
            base = {d:g.set_index("symbol").desired.to_dict() for d,g in reference[s][1].groupby("date")}
            for k in ks:
                plans = {}
                for i,d in enumerate(days):
                    original = base.get(d,{})
                    assets = alternative[d,s]
                    alt = dict.fromkeys(assets,sum(original.values())/cap)
                    mix = {sym:(original.get(sym,0.)+alt.get(sym,0.))/2 for sym in sorted(original.keys()|alt.keys())}
                    basebook = mix if k in ("MIX","UNION") else original
                    group = pd.Series(style[i],index=data["syms"])
                    if k=="MIX":
                        w=basebook
                    else:
                        if k=="SIZE":
                            signal = np.repeat(np.arange(5),3)*sign
                        else:
                            mode = "MASKTAIL" if k=="UNION" else k
                            o = forecasts[mode][0][i]
                            if mode=="MEAN":
                                signal = sign*o[:,0]
                            else:
                                positive,negative = o.T
                                signal = sign*(positive-negative)-.5*(negative if sign==1 else positive)
                        rank = (pd.Series(signal).rank().to_numpy()-8)/7
                        w = tilt(basebook,group,rank)
                        outputs.extend((d,s,k,j,float(v)) for j,v in enumerate(signal))
                    assert np.isclose(sum(w.values()),sum(basebook.values())) and all(v>=0 for v in w.values())
                    plans[d] = {(sign,n):v for n,v in w.items() if v>0}
                    stock_rows.extend((d,s,k,n,float(basebook[n]),v,int(group[n])) for n,v in w.items())
                by_side[s].append(study.ledger(OUT,phase,s+"_"+k,frame,schedule,plans))
        for name,rows,cols in [("styles",outputs,["date","side","rule","group","score"]),
                               ("stocks",stock_rows,["date","side","rule","symbol","base_weight","weight","group"])]:
            save(OUT/f"{phase}_{name}.parquet",lambda p:pd.DataFrame(rows,columns=cols).to_parquet(p,index=False))
    pure.finish(OUT,phase,by_side)


def preflight():
    torch.manual_seed(42)
    net = StyleTransformer()
    a = torch.randn(2,60,15,8)
    mask = torch.rand(2,15,12)<.35
    original = net(a,mask)[1]
    changed = a.permute(0,2,1,3).reshape(2,15,12,5,8).clone()
    changed[mask] += 20
    again = net(changed.reshape(2,15,60,8).permute(0,2,1,3),mask)[1]
    torch.testing.assert_close(original,again)
    b = {"a":.5,"b":.2,"c":.3}
    w = tilt(b,pd.Series({"a":1,"b":8,"c":-1}),np.linspace(-1,1,15))
    assert w["c"]==.3 and np.isclose(sum(w.values()),1)
    pure.dump(OUT/"ready.json",dict(mask_excludes_input=True,missing_stocks_hold_weight=True))


def publish():
    files = [RAW,ADJ,*pure.inputs(),*[B0/ph/"direct/L20.parquet" for ph in ("validation","test")]]
    deps = [ROOT/"scripts"/n for n in ("pure_sleeve_study.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    stages = {"preflight":["ready.json"],"build":["panel.npz","data.json"]}
    for mode in ("PRE",*MODES):
        for seed in SEEDS:
            key = mode+str(seed)
            stages[key]=[key+".pt",key+".json"]
    stages.update({"lock":["fit.json"],"validation":["selection.json","validation_stocks.parquet"],"history":["complete.json","test_metrics.csv"]})
    study.publish("pure_style_transformer","a001",Path(__file__),ROOT/"docs/research_20261204_pure_style_transformer_protocol.md",deps,files,
                  stages,prerequisite="announcement_drift_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    action=sys.argv[1]
    if action in ("preflight","build","publish"):
        {"preflight":preflight,"build":build,"publish":publish}[action]()
    elif action=="lock":
        pure.dump(OUT/"fit.json",{m+str(s):pure.read(OUT/(m+str(s)+".json")) for m in MODES for s in SEEDS})
    elif action in ("history","validation"):
        evaluate("test" if action=="history" else action)
    else:
        train(action[:-2],int(action[-2:]))
