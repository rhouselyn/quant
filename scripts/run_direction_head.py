"""Matched allocation-head ablations on the registered long/short calendar."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import rank_risk_parent as parent
from run_rank_risk import ARM, LEGACY, ORDERS, OUT, REFERENCE, ROOT, SEEDS, atomic, sha, write

ROSTER = ROOT / "outputs/bce_old_roster_vectors_v1"
CAL = ROOT / "outputs/rank_risk_v1/a003/validation_calendar.csv"
TRAINED = ("LN", "DERF", "MIL", "BRIER")
torch.set_num_threads(4)


class Derf(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(.5))
        self.shift = nn.Parameter(torch.tensor(0.))
        self.weight = nn.Parameter(torch.ones(32))
        self.bias = nn.Parameter(torch.zeros(32))

    def forward(self, x):
        return self.weight * torch.erf(x * self.alpha + self.shift) + self.bias


class Head(parent.LegPool):
    def __init__(self, kind):
        super().__init__(False)
        self.kind = kind
        if kind == "DERF":
            self.norm, self.final_norm = Derf(), Derf()
        if kind == "MIL":
            self.value = nn.Linear(32, 8)
            self.gate = nn.Linear(32, 8)
            self.score = nn.Linear(8, 1, bias=False)
            nn.init.zeros_(self.score.weight)

    def projected(self, h):
        if self.kind == "MIL":
            scores = self.score(self.value(h).tanh() * self.gate(h).sigmoid())
            legs = [torch.sum(g.softmax(1) * x, dim=1) for g, x in
                    zip(scores.split((40, 10), dim=1), h.split((40, 10), dim=1))]
            p = torch.stack(legs, dim=1)
        else:
            p = self.pool(h)
        p = self.norm(p)
        return self.output(self.final_norm(p + self.ffn(p)).flatten(1)).flatten()

    def forward(self, x):
        return self.projected(self.proj(x))


def original(seed):
    return torch.load(ROOT / f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt", weights_only=True)


def fit(kind, seed, tensors, path, stop=100):
    x, y, w, vx, vy = tensors
    torch.manual_seed(seed)
    net = Head(kind)
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.01)
    trace, best, best_step, best_params = [], float("inf"), 0, None
    if path.exists():
        cp = torch.load(path, weights_only=True)
        net.load_state_dict(cp["state"])
        opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        trace, best, best_step, best_params = cp["trace"], cp["best"], cp["best_step"], cp["best_params"]
    projected = None
    for step in range(len(trace)+1, stop+1):
        if step > 10 and projected is None:
            net.proj.requires_grad_(False)
            with torch.no_grad():
                projected = net.proj(x)
        logit = net(x) if projected is None else net.projected(projected)
        values = (logit.sigmoid()-y).square() if kind == "BRIER" else F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        loss = (values*w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            value = float(F.binary_cross_entropy_with_logits(net(vx), vy))
        assert np.isfinite([loss.item(), value]).all()
        trace.append([loss.item(), value])
        if value < best:
            best, best_step, best_params = value, step, copy.deepcopy(net.state_dict())
        if step % 10 == 0 or step == stop:
            cp = dict(state=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), trace=trace,
                      best=best, best_step=best_step, best_params=best_params)
            atomic(path, lambda p: torch.save(cp, p))
    return best_step, best, best_params


def prepare():
    cal = pd.read_csv(CAL, parse_dates=["date"]).set_index("date").logit
    days = pd.DatetimeIndex(cal.dropna().index)
    assert len(days) == 140 and len(cal) == 153
    dates = json.loads((ROSTER / "dates.json").read_text())
    labeled = days.get_indexer(pd.DatetimeIndex(dates["validation"]))
    assert len(labeled) == 123 and (labeled >= 0).all()
    scores, paths = [], []
    for seed in SEEDS:
        path = LEGACY / ("features.npz" if seed == 42 else f"features_s{seed}.npz")
        paths.append(path)
        with np.load(path) as f:
            ix = pd.DatetimeIndex(f["dates"]).get_indexer(days)
            assert (ix >= 0).all()
            if not scores:
                symbols, available = f["symbols"], f["available"][ix]
            np.testing.assert_array_equal(symbols, f["symbols"])
            np.testing.assert_array_equal(available, f["available"][ix])
            scores.append(parent.standard_scores(f["score"][ix], available))
    groups = parent.groups_for(dict(available=available, symbols=symbols, score=np.mean(scores, axis=0)), days)
    signals = []
    for seed, path in zip(SEEDS, paths):
        with np.load(path) as f:
            ix = pd.DatetimeIndex(f["dates"]).get_indexer(days)
            z = f["z"][ix]
        x = np.stack([parent.stock_inputs(z,i,(l[:40],s[:10]))[2] for i,(l,s) in enumerate(groups)])
        with np.load(ROSTER / f"old_s{seed}_data.npz") as f:
            np.testing.assert_array_equal(x[labeled], f["vx"])
        atomic(OUT / f"val_{seed}.pt", lambda p: torch.save(torch.from_numpy(x), p))
        cp = original(seed)
        m = Head("LN")
        m.load_state_dict(cp["state"])
        with torch.no_grad():
            signals.append(m((torch.from_numpy(x)-cp["mu"])/cp["sd"]).numpy())
    np.testing.assert_allclose(np.mean(signals, axis=0), cal.loc[days], rtol=0, atol=2e-6)
    torch.manual_seed(1)
    x, y = torch.randn(8,50,129), torch.rand(8).round()
    tensors = x,y,torch.ones(8),x[:4],y[:4]
    for kind in TRAINED:
        torch.manual_seed(42)
        m = Head(kind)
        if kind == "MIL":
            torch.manual_seed(42)
            n = Head("LN")
            torch.testing.assert_close(m(x), n(x), atol=1e-6, rtol=0)
        a = fit(kind, 42, tensors, OUT / f"smoke_{kind}_full.pt", 13)
        file = OUT / f"smoke_{kind}_resume.pt"
        fit(kind, 42, tensors, file, 10)
        b = fit(kind, 42, tensors, file, 13)
        assert a[:2] == b[:2] and all(torch.equal(v,b[2][k]) for k,v in a[2].items())
        ca,cb = [torch.load(p,weights_only=True) for p in (OUT/f"smoke_{kind}_full.pt",file)]
        assert ca["trace"] == cb["trace"] and all(torch.equal(v,cb["state"][k]) for k,v in ca["state"].items())
    write("ready.json", dict(usable=len(days), verified=len(labeled), arrays={str(s):sha(OUT/f"val_{s}.pt") for s in SEEDS}))


def training(seed):
    cp = original(seed)
    with np.load(ROSTER/f"old_s{seed}_data.npz") as f:
        scale = lambda name: (torch.from_numpy(f[name])-cp["mu"])/cp["sd"]
        tensors = (scale("aug_x"), torch.from_numpy(f["aug_y"]>0).float(), torch.from_numpy(f["aug_w"]).float(),
                   scale("vx"),torch.from_numpy(f["vy"]>0).float())
    assert len(tensors[0])==1181 and abs(float(tensors[2].sum())-473)<1e-4
    rows=[]
    for kind in TRAINED:
        path = OUT/f"{kind}_{seed}.pt"
        step, bce, state = fit(kind, seed, tensors, path)
        assert len(torch.load(path,weights_only=True)["trace"]) == 100
        rows.append(dict(kind=kind,seed=seed,step=step,bce=bce,sha=sha(path)))
        print(kind,seed,step,bce,flush=True)
    write(f"trained_{seed}.json", rows)


def logits(phase, kinds, days):
    scores = {}
    for seed in SEEDS:
        cp = original(seed)
        rows = json.loads((OUT/f"trained_{seed}.json").read_text())
        if phase == "validation":
            assert sha(OUT/f"val_{seed}.pt") == json.loads((OUT/"ready.json").read_text())["arrays"][str(seed)]
            x = torch.load(OUT/f"val_{seed}.pt",weights_only=True)
        else:
            np.testing.assert_array_equal(days,pd.DatetimeIndex(json.loads((ROSTER/"dates.json").read_text())["test"]))
            with np.load(ROSTER/f"old_s{seed}_data.npz") as f:
                x = torch.from_numpy(f["hx"])
        x = (x-cp["mu"])/cp["sd"]
        for k in ["ORIGINAL",*kinds]:
            model = Head("LN" if k == "ORIGINAL" else k)
            if k == "ORIGINAL":
                state=cp["state"]
            else:
                path=OUT/f"{k}_{seed}.pt"
                assert sha(path) == next(r["sha"] for r in rows if r["kind"]==k)
                state=torch.load(path,weights_only=True)["best_params"]
            model.load_state_dict(state)
            with torch.no_grad():
                scores.setdefault(k,[]).append(model(x).numpy())
    return pd.DataFrame({k:np.mean(v,axis=0) for k,v in scores.items()},index=days)


def evaluate(phase):
    lock = None
    if phase == "validation":
        cal = pd.read_csv(CAL,parse_dates=["date"]).set_index("date").logit
        kinds = list(TRAINED)
    else:
        lock=json.loads((OUT/"selection.json").read_text())
        assert sha(OUT/"validation_metrics.csv")==lock["metrics_sha"]
        assert all(sha(OUT/f"trained_{s}.json")==lock["trained"][str(s)] for s in SEEDS)
        cal=pd.read_csv(ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",parse_dates=["date"]).set_index("date").fixed_5
        kinds=[] if lock["selected"]=="ORIGINAL" else [lock["selected"].split("_")[0]]
    z=logits(phase,kinds,cal.dropna().index).reindex(cal.index)
    np.testing.assert_allclose(z.ORIGINAL,cal,rtol=0,atol=2e-6,equal_nan=True)
    np.testing.assert_array_equal(z.ORIGINAL.gt(0),cal.gt(0))
    atomic(OUT/f"{phase}_logits.csv",lambda p:z.to_csv(p))
    folder=ORDERS/phase/ARM
    frame=pd.read_parquet(folder/"L20.parquet")
    frame=frame.loc[frame.date.isin(cal.index)]
    dates=frame[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(dates.date,cal.index)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    books={}
    for tag,spec in (("L20",(20,0,1.,0.)),("S10",(0,10,0.,1.)),("LS50",(20,10,.5,.5))):
        df=pd.read_parquet(folder/(tag+".parquet"))
        books[tag]={d:parent.pick_targets(g,*spec) for d,g in df.loc[df.date.isin(cal.index)].groupby("date")}
    shares={"ORIGINAL":z.ORIGINAL.gt(0).astype(float)}
    for kind in kinds:
        direct=z[kind].gt(0).astype(float)
        shares[kind+"_half"]=(direct+shares["ORIGINAL"])/2
        shares[kind+"_direct"]=direct
    if lock:
        shares={k:v for k,v in shares.items() if k in ("ORIGINAL",lock["selected"])}
    all_weeks=[]
    for key,long_frac in shares.items():
        def picker(g,*_):
            day=g.date.iloc[0]
            if pd.isna(cal.loc[day]):
                return {}
            return books[{1.:"L20",0.:"S10",.5:"LS50"}[long_frac.loc[day]]][day]
        for fee,borrow in ((10,.0835),(30,.12)):
            w,_=parent.replay(frame,cal.index,(20,10,0.,0.),fee,borrow,target_picker=picker)
            if key=="ORIGINAL":
                p=ROOT/"outputs/rank_risk_v1/a005"/f"{phase}_weeks.parquet"
                ref=pd.read_parquet(p).query("arm=='top_equal' and fee==@fee").sort_values("date")
                np.testing.assert_array_equal(w.date,ref.date)
                for col in ("net","gross_ret","turnover","borrow_cost","trading_cost","long_w","short_w"):
                    np.testing.assert_allclose(w[col],ref[col],rtol=0,atol=1e-12)
            all_weeks.append(w.merge(dates,on="date",validate="one_to_one").assign(arm=key,fee=fee))
        print(phase,key,flush=True)
    weeks=pd.concat(all_weeks,ignore_index=True)
    atomic(OUT/f"{phase}_weeks.parquet",lambda p:weeks.to_parquet(p,index=False))
    records=[]
    for (key,fee),g in weeks.groupby(["arm","fee"]):
        base=weeks.loc[weeks.arm.eq("ORIGINAL") & weeks.fee.eq(fee)].set_index("date")
        for period,s in [("all",g),("through2025",g[g.date.dt.year<=2025]),*g.groupby(g.date.dt.year)]:
            a=s.net.to_numpy()
            b=base.loc[s.date].net.to_numpy()
            records.append(dict(arm=key,fee=fee,period=str(period),weeks=len(s),**parent.independently_calculated(s),
                                **parent.paired(a,b),ex_best3_bps=np.sort(a-b)[:-3].mean()*1e4))
    table=pd.DataFrame(records)
    file=OUT/f"{phase}_metrics.csv"
    atomic(file,lambda p:table.to_csv(p,index=False))
    def gate(key,period="all"):
        values=table.loc[table.period.eq(period)].set_index(["arm","fee"])
        c=values.loc[key];b=values.loc["ORIGINAL"]
        return (c.cagr-b.cagr).min(),(b.max_drawdown-c.max_drawdown).min()
    if not lock:
        eligible=[]
        for key in shares:
            if key.startswith(("ORIGINAL","LN")):
                continue
            years=table.loc[table.arm.eq(key)&table.fee.eq(10)&table.period.isin(["2018","2019","2020"])]
            if min(gate(key))>0 and (years.mean_delta_bps>0).sum()>=2:
                eligible.append(key)
        selected=max(eligible,key=lambda k:gate(k)[0]) if eligible else "ORIGINAL"
        write("selection.json",dict(selected=selected,eligible=eligible,metrics_sha=sha(file),
              trained={str(s):sha(OUT/f"trained_{s}.json") for s in SEEDS}))
    else:
        selected=lock["selected"]
        passed=selected!="ORIGINAL" and min(gate(selected))>0 and gate(selected,"through2025")[0]>0
        write("complete.json",dict(selected=selected,historical_gate=bool(passed),rows=len(weeks),metrics_sha=sha(file),
              ledger_sha=sha(OUT/"test_weeks.parquet"),selection_sha=sha(OUT/"selection.json")))


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="preflight":
        prepare()
    elif stage=="train":
        training(int(sys.argv[2]))
    else:
        assert stage in ("validation","history")
        evaluate("validation" if stage=="validation" else "test")
