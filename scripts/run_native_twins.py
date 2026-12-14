"""Estimate stock and portfolio payoffs for the same native three-encoder roster."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_native_sleeves as native
import run_side_experts as prior
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
DATES = ROOT / "outputs/bce_old_roster_vectors_v1/dates.json"
ARMS = ("ALL_BAG", "LOCK_BAG", "ALL_DENSE", "LOCK_DENSE")
CAP = (40, 10)


def dump(name, obj):
    save(OUT/name, lambda path: path.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8"))


def roster(context):
    dates = pd.DatetimeIndex(context.index.get_level_values("date").unique()).sort_values()
    scores = []
    for seed in native.SEEDS:
        with np.load(native.cache(seed)) as f:
            if not scores:
                symbols = pd.Index(f["symbols"])
                full = pd.DatetimeIndex(f["dates"])
                dates = dates.intersection(full).sort_values()
                ix = full.get_indexer(dates)
                available = f["available"][ix]
            np.testing.assert_array_equal(f["dates"], full)
            np.testing.assert_array_equal(f["symbols"], symbols)
            np.testing.assert_array_equal(f["available"][ix], available)
            from rank_risk_parent import standard_scores
            scores.append(standard_scores(f["score"][ix], available))
    score = np.mean(scores, axis=0)
    ids = np.full((len(dates), sum(CAP)), -1, dtype=int)
    for i, d in enumerate(dates):
        g = context.xs(d).reindex(symbols)
        use = np.flatnonzero(available[i] & np.isfinite(score[i]))
        order = np.lexsort((symbols.to_numpy()[use], -score[i, use]))
        ls = use[order[:40]]
        liquid = g.amount.iloc[use].where(lambda a: a > 0).rank(pct=True).gt(.6)
        eligible = liquid & g.short_ok.iloc[use].fillna(False) & ~symbols[use].isin(symbols[ls])
        pool = use[eligible.to_numpy(bool)]
        ss = pool[np.lexsort((symbols.to_numpy()[pool], score[i, pool]))[:10]]
        ids[i, :len(ls)] = ls
        ids[i, 40:40+len(ss)] = ss
    return dates, symbols, ix, ids


def vectors(seed, ix, ids):
    with np.load(native.cache(seed)) as f:
        raw = f["z"][ix[:,None], ids.clip(min=0)]
    raw[ids < 0] = 0
    assert np.isfinite(raw).all()
    return raw


class Twin(nn.Module):
    def __init__(self):
        super().__init__()
        self.stock = nn.Linear(128, 24)
        self.common = nn.Linear(48, 1)
        self.local = nn.Linear(24, 1, bias=False)

    def forward(self, x, mask):
        h = self.stock(x).tanh() * mask.unsqueeze(-1)
        pools = [a.sum(1)/b.sum(1, keepdim=True).clamp_min(1)
                 for a,b in zip(h.split(CAP, dim=1), mask.split(CAP, dim=1))]
        common = self.common(torch.cat(pools, dim=1))
        return (common + self.local(h).squeeze(-1))*mask, common


def loss(pred, target, valid, mode):
    losses = []
    for a,b,m in zip(pred.split(CAP, 1), target.split(CAP, 1), valid.split(CAP, 1)):
        if mode == "BAG":
            losses.append(F.huber_loss(a.mean(1), b.mean(1), delta=2.))
        else:
            losses.append(((F.huber_loss(a,b,delta=2.,reduction="none")*m).sum(1)/m.sum(1).clamp_min(1)).mean())
    return sum(losses)/2


def fit(x, y, present, valid, mode, seed, path, steps):
    torch.manual_seed(seed)
    net = Twin()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    start = 0
    if path.exists():
        cp = torch.load(path, weights_only=True)
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        start = cp["step"]
    for step in range(start+1, steps+1):
        ix = np.random.default_rng(seed+step*1000).choice(len(x), min(32,len(x)), replace=False)
        pred,_ = net(x[ix], present[ix])
        error = loss(pred, y[ix], valid[ix], mode)
        assert torch.isfinite(error)
        opt.zero_grad()
        error.backward()
        opt.step()
        if step%40 == 0 or step == steps:
            save(path, lambda p: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, loss=error.item()), p))
    return net


def preflight():
    torch.manual_seed(42)
    x = torch.randn(9, 50, 128)
    y = torch.randn(9,50)
    mask = torch.ones_like(y)
    net = Twin()
    a,_ = net(x,mask)
    perm = torch.cat([torch.randperm(40),40+torch.randperm(10)])
    b,_ = net(x[:,perm],mask[:,perm])
    torch.testing.assert_close(a[:,perm],b)
    target = torch.zeros_like(y)
    target[:,:40:2] = 1
    target[:,1:40:2] = -1
    assert loss(y*0,target,mask,"BAG") == 0 and loss(y*0,target,mask,"DENSE") > 0
    for mode in ("BAG","DENSE"):
        args=(x,y,mask,mask,mode,42)
        a=fit(*args,OUT/(mode+"_smoke.pt"),8)
        p=OUT/(mode+"_restart.pt")
        fit(*args,p,3)
        b=fit(*args,p,8)
        assert all(torch.equal(v,q) for v,q in zip(a.parameters(),b.parameters()))
    dump("ready.json", dict(permutation=True, offsetting_errors=True, restart=True))


def design(raw, mask, scale):
    z = np.clip((raw-np.asarray(scale["mean"], dtype=np.float32))/np.asarray(scale["sd"],dtype=np.float32),-5,5)
    return torch.from_numpy(np.where(mask[:,:,None],z,0.).astype(np.float32))


def train():
    d=pd.read_parquet(prior.TRAIN/"weekly.parquet",columns=[*prior.KEY,"amount","observed"])
    d=d[d.date.lt("2018-01-01")].set_index(prior.KEY)
    d["amount"]=d.amount.where(d.observed)
    d["short_ok"]=True
    dates, symbols, ix, ids = roster(d)
    lab=pd.read_parquet(prior.TRAIN/"labels.parquet")
    ok=(lab.valid & np.isfinite(lab.ret) & lab.decision_at.lt(lab.entry_at) & lab.entry_at.lt(lab.exit_at)
        & lab.exit_at.le(lab.label_available_at) & lab.label_available_at.lt(pd.Timestamp("2018",tz="Asia/Shanghai")))
    data=lab[ok].pivot(index="date",columns="symbol",values="ret").reindex(index=dates, columns=symbols)
    y=100*np.expm1(np.take_along_axis(data.to_numpy(), ids.clip(min=0), axis=1))
    mask=ids>=0
    valid=np.isfinite(y)&mask
    good=(valid[:,:40].sum(1)>=32)&(valid[:,40:].sum(1)>=8)
    original=pd.DatetimeIndex(json.loads(DATES.read_text())["train"])
    assert len(original)==473 and original.max()<pd.Timestamp("2018")
    models={}
    for seed in native.SEEDS:
        raw=vectors(seed,ix,ids)
        for window, selected in (("ALL",good),("LOCK",good&dates.isin(original))):
            assert selected.sum()>=380
            flat=raw[selected][mask[selected]]
            scale=dict(mean=flat.mean(0,dtype=float).tolist(),sd=np.maximum(flat.std(0,dtype=float),1e-5).tolist())
            x=design(raw[selected],mask[selected],scale)
            m=torch.tensor(mask[selected],dtype=torch.float32)
            v=torch.tensor(valid[selected],dtype=torch.float32)
            target=torch.tensor(np.where(valid[selected],y[selected],0.),dtype=torch.float32)
            for mode in ("BAG","DENSE"):
                name=f"{window}_{mode}_{seed}"
                path=OUT/(name+".pt")
                fit(x,target,m,v,mode,seed,path,160)
                models[name]=dict(scale=scale,sha=sha(path),weeks=int(selected.sum()),first=str(dates[selected][0].date()),
                                  last=str(dates[selected][-1].date()))
                print(name, selected.sum(), flush=True)
    dump("fit.json",dict(models=models,train_dates=[str(d.date()) for d in dates[good]],
                         matched_dates=[str(d.date()) for d in dates[good&dates.isin(original)]]))


def evaluate(phase):
    signal=study.calendar(phase)
    arms=["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    frame,schedule,original=study.phase_inputs(phase,signal)
    orders={a:{} for a in arms}
    for d,z in signal.items():
        side,sgn,cap=("long",1,20) if z>0 else ("short",-1,10)
        orders["BASE"][d]={} if pd.isna(z) else {(sgn,n):1/cap for n in original.get((d,side),[])[:cap]}
    stocks=[]
    totals=[]
    if len(arms)>1:
        dates,symbols,ix,ids=roster(frame.set_index(prior.KEY)[["amount","short_ok"]])
        np.testing.assert_array_equal(dates,signal.index)
        mask=ids>=0
        present=torch.tensor(mask,dtype=torch.float32)
        models=json.loads((OUT/"fit.json").read_text())["models"]
        values={a:np.zeros(ids.shape) for a in arms[1:]}
        for seed in native.SEEDS:
            raw=vectors(seed,ix,ids)
            for a in arms[1:]:
                name=f"{a}_{seed}"
                item=models[name]
                path=OUT/(name+".pt")
                assert sha(path)==item["sha"]
                net=Twin()
                net.load_state_dict(torch.load(path,weights_only=True)["net"])
                with torch.no_grad():
                    pred,common=net(design(raw,mask,item["scale"]),present)
                values[a]+=pred.numpy()/(100.*len(native.SEEDS))
                di,si=np.where(mask)
                stocks.append(pd.DataFrame(dict(date=dates[di],symbol=symbols[ids[di,si]],arm=a,seed=seed,
                    side=np.where(si<40,"L","S"),stock_return=pred.numpy()[di,si]/100,common=common.numpy()[di,0]/100)))
        costs=frame.groupby("date").borrow_days.first()*.0835/365
        for a,pred in values.items():
            for i,d in enumerate(dates):
                ls,ss=[symbols[v[v>=0]] for v in np.split(ids[i],[40])]
                l=pred[i,:40].sum()/40
                s=(-pred[i,40:].sum()-costs[d]*len(ss))/10
                choose_long=bool(len(ls) and (not len(ss) or l>=s))
                names,sgn,cap=(ls,1,40) if choose_long else (ss,-1,10)
                orders[a][d]={(sgn,n):1/cap for n in names}
                totals.append(dict(date=d,arm=a,long=l,short=s,borrow=costs[d],long_action=choose_long))
    save(OUT/f"{phase}_stocks.parquet",lambda p:(pd.concat(stocks) if stocks else pd.DataFrame()).to_parquet(p,index=False))
    save(OUT/f"{phase}_payoffs.csv",lambda p:pd.DataFrame(totals).to_csv(p,index=False))
    replay=[study.ledger(OUT,phase,a,frame,schedule,orders[a]) for a in arms]
    study.finish(OUT,phase,arms,replay,prior.gate,prior.gate)


def publish(attempt):
    source=ROOT/"outputs/native_sleeves_v1/a001/source"
    files=[DATES,*(native.cache(s) for s in native.SEEDS),*(prior.TRAIN/n for n in ("labels.parquet","weekly.parquet","manifest.json"))]
    deps=[source/n for n in ("run_native_sleeves.py","run_side_experts.py","rank_risk_parent.py","run_cross_rank_expert.py")]
    study.publish("native_twins",attempt,Path(__file__),ROOT/"docs/research_20261203_native_twins_protocol.md",deps,files,
                  {"preflight":["ready.json"],"train":["fit.json",*(f"{a}_{s}.pt" for a in ARMS for s in native.SEEDS)],
                   "validation":["selection.json","validation_metrics.csv"],"history":["complete.json","test_metrics.csv"]},
                  prerequisite="native_sleeves_a001_history")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
