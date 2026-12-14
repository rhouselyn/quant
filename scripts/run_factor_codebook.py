"""Train stock path experts with continuous, discrete and economically anchored routing."""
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
from run_cross_rank_expert import save, sha

ROOT,OUT = study.ROOT,Path(__file__).resolve().parent.parent
FEATURES = ["ret1","ret5","vol5","volume_z5","close_pos","d_on"]
MARKET = ["market_ret1","market_ret4","market_ret12","market_vol20","breadth","activity"]
MODES = ("SOFT","VQ","ANCHOR","REGRET")
ARMS = (*MODES,"REGRET_OWN")
OOF = (ROOT/"outputs/tail_rerank_v1/oof_source.parquet",
       ROOT/"outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet")
CUT = pd.Timestamp("2018",tz="Asia/Shanghai")
STEPS = 480


def dump(name,obj):
    save(OUT/name,lambda p:p.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8"))


def panel(directory,days):
    full = pd.date_range(days.min()-pd.Timedelta(weeks=7),days.max(),freq="W-FRI")
    assert days.isin(full).all()
    q = pd.read_parquet(directory/"weekly.parquet",columns=prior.KEY+FEATURES+["observed","amount"],
                        filters=[("date",">=",full[0]),("date","<=",full[-1])]).set_index(prior.KEY).sort_index()
    syms = pd.Index(sorted(q.index.get_level_values("symbol").unique()))
    key = pd.MultiIndex.from_product([full,syms],names=prior.KEY)
    q = q.reindex(key)
    ok = q.observed.eq(True)
    v = q[FEATURES].where(ok).replace([np.inf,-np.inf],np.nan)
    ranks = v.groupby(level=0).rank(pct=True)*2-1
    ranks["absolute_return"] = (v.ret1/.05).clip(-4,4)
    ranks["observed"] = ok.astype(float)
    x = ranks.fillna(0.).to_numpy("float32").reshape(len(full),len(syms),-1)
    ix = full.get_indexer(days)
    slices = np.stack([x[ix-j] for j in reversed(range(8))],axis=2)
    live = ok.to_numpy().reshape(len(full),-1)[ix]
    liquid = q.amount.where(ok & q.amount.gt(0)).groupby(level=0).rank(pct=True).gt(.6).to_numpy().reshape(len(full),-1)[ix]
    m = pd.read_csv(directory/"market_features.csv",parse_dates=["date"]).set_index("date")
    m = m[MARKET].reindex(days).to_numpy(float)
    return torch.from_numpy(slices),torch.from_numpy(live),syms,m,liquid


def oof(days,syms):
    book = np.zeros((len(days),2,len(syms)),dtype="float32")
    for j,path in enumerate(OOF):
        f = pd.read_parquet(path,columns=["date","symbol","decision_at","fold_cutoff","score_long","score_short","amount","short_ok"])
        f = f[f.date.isin(days)].dropna(subset=["score_long","score_short"])
        assert f.fold_cutoff.le(f.decision_at).all()
        for d,g in f.groupby("date"):
            if j:
                g = g[g.short_ok & g.amount.where(g.amount.gt(0)).rank(pct=True).gt(.6)]
            n = (20,10)[j]
            picks = g.sort_values([("score_long","score_short")[j],"symbol"],ascending=[bool(j),True]).head(n)
            ix = syms.get_indexer(picks.symbol)
            assert np.all(ix>=0)
            book[days.get_loc(d),j,ix] = 1/n
    return torch.from_numpy(book)


class FactorExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(nn.Flatten(-2),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,12))
        self.codes = nn.Parameter(F.normalize(torch.randn(8,12),dim=-1))
        self.factor = nn.Linear(12,8)
        self.market = nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,1))
        self.register_buffer("corners",torch.cartesian_prod(*[torch.tensor([-1.,1.])]*3))

    def forward(self,x,m,live,mode):
        h = self.path(x)
        latent,codes = F.normalize(h,dim=-1),F.normalize(self.codes,dim=-1)
        distance = 2-2*(latent@codes.T)
        soft = (-distance/.35).softmax(-1)
        hard = F.one_hot(distance.argmin(-1),8).to(x.dtype)
        weights = soft if mode=="SOFT" else hard+(soft-soft.detach())
        denominator = live.sum(-1,keepdim=True).clamp_min(1)
        mix = (weights*live.unsqueeze(-1)).sum(1)/denominator
        raw = (weights*self.factor(h)).sum(-1)
        relative = raw-(raw*live).sum(1,keepdim=True)/denominator
        market = self.market(torch.cat([m,mix],-1))
        mu = market+relative
        hints = x[:,:,-1,[1,2,3]]
        anchor = (2*hints@self.corners.T).softmax(-1)
        mask = live.to(x.dtype)
        count = mask.sum().clamp_min(1)
        align = (-(anchor*soft.clamp_min(1e-8).log()).sum(-1)*mask).sum()/count
        chosen = hard@codes
        commit = (((chosen-latent.detach()).square().sum(-1)+.25*(latent-chosen.detach()).square().sum(-1))*mask).sum()/count
        return mu,market,soft,mix,commit,align


def train_data():
    cal = pd.read_parquet(prior.TRAIN/"sessions.parquet").dropna(subset=["decision_at","entry_at","exit_at"])
    cal = cal[(cal.exit_at<CUT)&(cal.decision_at<cal.entry_at)&(cal.entry_at<cal.exit_at)].sort_values("date")
    days = pd.DatetimeIndex(cal.date)
    x,live,syms,m,_ = panel(prior.TRAIN,days)
    f = pd.read_parquet(prior.TRAIN/"labels.parquet")
    f = f[f.valid & f.ret.notna() & f.decision_at.lt(f.entry_at) & f.entry_at.lt(f.exit_at)
          & f.exit_at.le(f.label_available_at) & f.label_available_at.lt(CUT) & f.date.isin(days)]
    y = (100*np.expm1(f.set_index(prior.KEY).ret)).unstack("symbol").reindex(index=days,columns=syms).to_numpy("float32")
    mask = torch.from_numpy(np.isfinite(y)) & live
    select = (mask.sum(1).numpy()>=30)&np.isfinite(m).all(1)
    lo,med,hi = np.percentile(m[select],[25,50,75],axis=0)
    scale = np.maximum(hi-lo,1e-5)
    market = torch.tensor(np.clip((m-med)/scale,-4,4),dtype=torch.float32)
    carry = ((cal.exit_at-cal.entry_at).dt.total_seconds().to_numpy()/86400*100*.0835/365).astype("float32")
    books = oof(days,syms)
    info = dict(center=med.tolist(),scale=scale.tolist(),training_weeks=int(select.sum()),training_stocks=int(mask[select].sum()),
                first=str(days[select][0].date()),last=str(days[select][-1].date()),last_known=str(f.label_available_at.max()),
                full_proxy_weeks=int((books[select].sum(-1)>.995).all(-1).sum()))
    return [v[select] for v in (x,live,market,torch.tensor(np.nan_to_num(y)),mask,books,torch.tensor(carry))],info


def objective(net,batch,mode):
    x,live,m,y,valid,books,carry = batch
    mu,market,soft,mix,commit,align = net(x,m,live,mode)
    count = valid.sum(1).clamp_min(1)
    center = (y*valid).sum(1)/count
    rel = F.huber_loss(mu-market,y-center[:,None],delta=3.,reduction="none")
    loss = ((rel*valid).sum(1)/count).mean()+F.huber_loss(market.flatten(),center,delta=3.)
    if mode!="SOFT":
        loss = loss+.15*commit
    if mode in ("ANCHOR","REGRET"):
        loss = loss+.35*align
    if mode=="REGRET":
        coverage = (books*valid[:,None,:]).sum(-1)
        ok = (coverage>=.79).all(-1) & (books.sum(-1)>.995).all(-1)
        amount = ((books.sum(1)*y*valid).sum(1)+carry)
        estimate = (books.sum(1)*mu).sum(1)+carry
        regret = amount.abs().clamp(max=20)*F.softplus(-amount.sign()*estimate/2)
        loss = loss+.3*(regret*ok).sum()/ok.sum().clamp_min(1)
    return loss


def train(mode):
    values,info = train_data()
    torch.manual_seed(42)
    net = FactorExperts()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    path = OUT/(mode+".pt")
    step = 0
    if path.exists():
        ck = torch.load(path,weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
    sequence = np.random.default_rng(42).integers(0,len(values[0]),size=(STEPS,8))
    for i in range(step,STEPS):
        loss = objective(net,[v[sequence[i]] for v in values],mode)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5)
        opt.step()
        if (i+1)%80==0:
            save(path,lambda p:torch.save(dict(step=i+1,net=net.state_dict(),opt=opt.state_dict()),p))
            print(mode,i+1,float(loss.detach()),flush=True)
    dump(mode+".json",dict(**info,steps=STEPS,weights=sha(path)))


def lock():
    state = {a:bench.read(OUT/(a+".json")) for a in MODES}
    assert len({tuple(s["center"]) for s in state.values()})==1
    dump("fit.json",state)


def preflight():
    torch.manual_seed(42)
    net = FactorExperts()
    x = torch.randn(4,50,8,8)
    live = torch.rand(4,50)>.2
    m = torch.randn(4,6)
    perm = torch.randperm(50)
    for mode in MODES:
        a,center,_,mix,*_ = net(x,m,live,mode)
        b = net(x[:,perm],m,live[:,perm],mode)[0]
        torch.testing.assert_close(a[:,perm],b)
        torch.testing.assert_close((a*live).sum(1)/live.sum(1),center.flatten())
        torch.testing.assert_close(mix.sum(1),torch.ones(4))
    dump("ready.json",dict(equivariant=True,market_identity=True,experts=8))


def evaluate(phase):
    arms = ["BASE",*ARMS] if phase=="validation" else study.phase_arms(OUT,phase,ARMS)
    pairs = [bench.control(phase)]
    if len(arms)>1:
        dates = pd.DatetimeIndex(pairs[0][0].date.unique()).sort_values()
        frame,schedule,_ = study.phase_inputs(phase,pd.Series(0.,index=dates))
        snap = prior.STANDARD/("validation" if phase=="validation" else "history")
        x,live,syms,m,liquid = panel(snap,dates)
        q = frame.set_index(prior.KEY).short_ok.unstack().reindex(index=dates,columns=syms).eq(True).to_numpy()
        saved = bench.read(bench.BENCH/(phase+".json"))["files"]
        path = bench.BENCH/f"{phase}_orders.parquet"
        assert sha(path)==saved[path.name]
        books = pd.read_parquet(path).sort_values("rank")
        roster = {(d,s):syms.get_indexer(g.symbol) for (d,s),g in books.groupby(["date","side"])}
        fit = bench.read(OUT/"fit.json")
        recorded,stocks = [],[]
        for arm in arms[1:]:
            mode = arm.split("_")[0]
            net = FactorExperts().eval()
            weights = OUT/(mode+".pt")
            assert sha(weights)==fit[mode]["weights"]
            net.load_state_dict(torch.load(weights,weights_only=True)["net"])
            z = torch.tensor(np.clip((m-fit[mode]["center"])/fit[mode]["scale"],-4,4),dtype=torch.float32)
            plans = {d:{} for d in dates}
            for i,d in enumerate(dates):
                if not torch.isfinite(z[i]).all() or live[i].sum()<30:
                    continue
                with torch.no_grad():
                    out,market,prob,mix,_,_ = net(x[i:i+1],z[i:i+1],live[i:i+1],mode)
                val = out[0].numpy()
                if arm.endswith("_OWN"):
                    available = np.flatnonzero(live[i].numpy())
                    ls = available[np.argsort(-val[available],kind="stable")[:20]]
                    eligible = np.flatnonzero(live[i].numpy()&liquid[i]&q[i])
                    ss = eligible[np.argsort(val[eligible],kind="stable")[:10]]
                else:
                    ls,ss = [roster.get((d,s),np.array([],dtype=int)) for s in (1,-1)]
                assert np.all(ls>=0) and np.all(ss>=0)
                if len(ls)!=20 or len(ss)!=10 or not live[i,ls].all() or not live[i,ss].all():
                    continue
                day = schedule.iloc[i]
                carry = 100*.0835*(day.exit_at-day.entry_at).days/365
                long,short = float(np.mean(val[ls],dtype=float)),float(-np.mean(val[ss],dtype=float)-carry)
                side = 1 if long>=short else -1
                chosen = ls if side==1 else ss
                plans[d] = {(side,syms[k]):1/len(chosen) for k in chosen}
                recorded.append(dict(date=d,arm=arm,market_pct=market.item(),long_pct=long,short_pct=short,borrow_pct=carry,
                                     side=side,**{f"share{k}":v for k,v in enumerate(mix[0].tolist())}))
                for side_,idx in ((1,ls),(-1,ss)):
                    stocks.extend((d,arm,side_,syms[k],float(val[k]),int(prob[0,k].argmax())) for k in idx)
            pairs.append(study.ledger(OUT,phase,arm,frame,schedule,plans))
        save(OUT/f"{phase}_signals.parquet",lambda p:pd.DataFrame(recorded).to_parquet(p,index=False))
        cols = ["date","arm","side","symbol","return_pct","expert"]
        save(OUT/f"{phase}_stocks.parquet",lambda p:pd.DataFrame(stocks,columns=cols).to_parquet(p,index=False))
    study.finish(OUT,phase,arms,pairs,prior.gate,prior.gate)


def publish():
    root = ROOT/"outputs/rank_risk_v1/a005/source"
    inputs = [*OOF,bench.ARCH/"complete.json",prior.TRAIN/"labels.parquet",prior.TRAIN/"sessions.parquet",
              *[d/n for d in (prior.TRAIN,prior.STANDARD/"validation",prior.STANDARD/"history") for n in ("weekly.parquet","market_features.csv")]]
    for phase in ("validation","test"):
        receipt = bench.BENCH/(phase+".json")
        inputs.extend([receipt,*[bench.BENCH/n for n in bench.read(receipt)["files"]]])
    stages = {"preflight":["ready.json"],**{m:[m+".json",m+".pt"] for m in MODES},"lock":["fit.json"],
              "validation":["selection.json","validation_stocks.parquet"],"history":["complete.json","test_metrics.csv"]}
    study.publish("factor_codebook","a001",Path(__file__),ROOT/"docs/research_20261204_factor_codebook_protocol.md",
                  [ROOT/"scripts"/n for n in ("hybrid_book_benchmark.py","run_side_experts.py","run_cross_rank_expert.py")]
                  +[root/"rank_risk_parent.py"],inputs,stages,prerequisite="hybrid_benchmark_a001_test")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action = sys.argv[1]
    if action in MODES:
        train(action)
    elif action in ("validation","history"):
        evaluate("test" if action=="history" else action)
    else:
        {"publish":publish,"lock":lock,"preflight":preflight}[action]()
