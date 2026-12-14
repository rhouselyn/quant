"""Measure the two legs of native matched-stock forecasts independently."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import run_matched_opportunities as match
import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT / "outputs/matched_opportunities_v1/a001"
ANCHOR = ROOT / "outputs/announcement_drift_v1/a001"
SIDES = ("L", "S")
RULES = ("GAP", "OWN", "MIX")
FIELDS = ["gross_ret", "net", "turnover", "trading_cost", "borrow_cost", "short_w", "long_w"]


def dump(name, value):
    save(OUT/name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def residual(x, mask):
    return x - (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True)


def fit(x, y, seed, path, steps):
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[-1], 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    start = 0
    if path.exists():
        cp = torch.load(path, weights_only=True)
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        start = cp["step"]
    mask = torch.isfinite(y)
    assert mask.sum(-1).min() > 0
    target = residual(y.nan_to_num(), mask)[mask]
    for step in range(start+1, steps+1):
        pred = residual(model(x).squeeze(-1), mask)[mask]
        loss = F.huber_loss(pred, target, delta=2)
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 40 == 0 or step == steps:
            save(path, lambda p: torch.save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict()), p))
    return model


def preflight():
    torch.manual_seed(9)
    x = torch.randn(4, 20, 10)
    y = torch.randn(4, 20)
    y[:, -1] = torch.nan
    one = fit(x, y, 42, OUT/"direct.pt", 8)
    fit(x, y, 42, OUT/"resume.pt", 4)
    two = fit(x, y, 42, OUT/"resume.pt", 8)
    assert torch.equal(one.weight, two.weight)
    m = y.isfinite()
    torch.testing.assert_close(residual(y.nan_to_num(), m)[m], residual(y.nan_to_num()+3, m)[m])
    dump("ready.json", dict(resume=True, missing_mask=True, shift_invariant=True))


def train():
    pr = match.prior
    frame = match.read_week(pr.TRAIN/"weekly.parquet")
    frame = frame.loc[frame.index.get_level_values("date") < "2018"]
    context = frame[["amount"]].copy()
    context["amount"] = context.amount.where(frame.observed)
    context["short_ok"] = True
    raw = pd.read_parquet(pr.TRAIN/"labels.parquet")
    valid = (raw.valid & np.isfinite(raw.ret) & (raw.decision_at < raw.entry_at) & (raw.entry_at < raw.exit_at)
             & (raw.exit_at <= raw.label_available_at) & (raw.label_available_at < pd.Timestamp("2018", tz="Asia/Shanghai")))
    returns = np.expm1(raw[valid].set_index(pr.KEY).ret)
    by_date = {d: g.droplevel(0) for d, g in returns.groupby(level=0)}
    models = {}
    for seed in match.native.SEEDS:
        days, _, p, books, _, _ = match.collect(seed, context, frame)
        for k, side in enumerate(SIDES):
            stock = p[:, :, k*5:(k+1)*5]
            y = np.array([by_date.get(d, pd.Series(dtype=float)).reindex(pair[k]).to_numpy() for d, pair in zip(days, books)])
            ok = np.isfinite(y).sum(1) >= 16
            assert ok.sum() > 600
            params = match.scaling(stock[ok])
            target = torch.tensor(y[ok]*(100 if side == "L" else -100), dtype=torch.float32)
            key = f"{side}_{seed}"
            path = OUT/f"{key}.pt"
            fit(match.design(stock[ok], params), target, seed, path, 160)
            models[key] = dict(scaling=params, weeks=int(ok.sum()), weights=sha(path), dates=[str(d.date()) for d in days[ok]])
    dump("fit.json", dict(models=models, last_label=str(raw.loc[valid, "label_available_at"].max())))


def orders(path, phase, arm):
    f = pd.read_parquet(path/f"{phase}_events.parquet", columns=["date","symbol","desired","side"], filters=[("arm","=",arm)])
    assert not f.duplicated(["date","symbol"]).any()
    return {d: dict(zip(g.symbol, g.desired*g.side)) for d, g in f.groupby("date")}


def add(book, names, weight):
    for n in names:
        if n is not None:
            book[n] = book.get(n, 0.) + weight


def blend(first, second):
    return {n: .5*(first.get(n,0.)+second.get(n,0.)) for n in first.keys() | second.keys()}


def check_orders(got, reference):
    for d, actual in got.items():
        ref = reference.get(d,{})
        names = sorted(actual.keys() | ref.keys())
        np.testing.assert_allclose([actual.get(n,0.) for n in names], [ref.get(n,0.) for n in names], atol=1e-12, rtol=0)


def predict(phase, signal, frame, selected, plans):
    pr = match.prior
    weekly = match.read_week(pr.STANDARD/("validation" if phase=="validation" else "history")/"weekly.parquet")
    context = frame.set_index(pr.KEY)[["amount","short_ok"]]
    carry = frame.groupby("date").borrow_days.first().reindex(signal.index).to_numpy()*.0835/365
    own = json.loads((OUT/"fit.json").read_text())["models"]
    saved = json.loads((PARENT/"fit.json").read_text())["models"]
    diagnostics = {a:{d:{} for d in signal.index} for a in ("HALF","BAL")} if phase=="validation" else {}
    for seed in match.native.SEEDS:
        days, g, p, books, _, _ = match.collect(seed, context, weekly)
        np.testing.assert_array_equal(days,signal.index)
        m = saved[str(seed)]
        gx, px = match.design(g,m["weekly"]), match.design(p,m["pair"])
        gapnet = match.Opportunity(gx.shape[-1], px.shape[-1])
        path = PARENT/f"head_{seed}.pt"
        assert sha(path) == m["head"]
        gapnet.load_state_dict(torch.load(path,weights_only=True)["model"])
        with torch.no_grad():
            common, local, _ = gapnet(gx,px)
            spread = ((common+local)/100).numpy()
        for k, side in enumerate(SIDES):
            if side not in selected:
                continue
            key = f"{side}_{seed}"
            path = OUT/f"{key}.pt"
            assert sha(path) == own[key]["weights"]
            x = match.design(p[:,:,k*5:(k+1)*5],own[key]["scaling"])
            head = nn.Linear(x.shape[-1],1,bias=False)
            head.load_state_dict(torch.load(path,weights_only=True)["model"])
            with torch.no_grad():
                quality = head(x).squeeze(-1).numpy()
            budget = 1. if side=="L" else -.8
            for i, (d, pair) in enumerate(zip(days,books)):
                lg = match.balanced(spread[i] + carry[i]*np.array([s is not None for s in pair[1]])).astype(bool)
                keep = lg if side=="L" else ~lg
                best = match.balanced(quality[i]).astype(bool)
                names = np.asarray(pair[k],dtype=object)
                for a in selected[side]:
                    if a=="MIX":
                        continue
                    subset = names if a=="NATIVE" else names[keep if a=="GAP" else best]
                    add(plans[side+"_"+a][d],subset,budget/(len(subset)*3))
                if diagnostics:
                    sign = 1 if side=="L" else -1
                    add(diagnostics["HALF"][d],names,sign/120)
                    add(diagnostics["BAL"][d],names[keep],sign/60)
    for a,books in diagnostics.items():
        check_orders(books,orders(PARENT,phase,a))


def evaluate(phase):
    import rank_risk_parent as stats
    from run_characteristic_books import pure_gate
    signal = study.calendar(phase)
    frame, schedule, p6 = study.phase_inputs(phase,signal)
    if phase=="validation":
        selected = {s:["NATIVE",*RULES] for s in SIDES}
    else:
        lock = json.loads((OUT/"pure_lock.json").read_text())
        assert lock["metrics"] == sha(OUT/"validation_metrics.csv") and lock["fit"] == sha(OUT/"fit.json")
        selected = {s:list(dict.fromkeys(["OWN",a.split("_")[1]])) if a.endswith("_MIX") else [a.split("_")[1]] for s,a in lock["sides"].items()}
    plans = {"BASE":{}}
    for d,z in signal.items():
        key,sign,cap = ("long",1,20) if z>0 else ("short",-1,10)
        plans["BASE"][d] = {} if pd.isna(z) else {n:sign/cap for n in p6.get((d,key),[])[:cap]}
    for s, rules in selected.items():
        plans[s] = orders(ANCHOR,phase,s)
        for a in rules:
            plans[s+"_"+a] = {d:{} for d in signal.index}
    if selected:
        predict(phase,signal,frame,selected,plans)
    for s,rules in selected.items():
        if "MIX" in rules:
            plans[s+"_MIX"] = {d:blend(plans[s].get(d,{}),plans[s+"_OWN"][d]) for d in signal.index}
        if phase=="test" and "MIX" in rules:
            del plans[s+"_OWN"]
    pairs = []
    for arm, days in plans.items():
        targets = {d:{(1 if w>0 else -1,n):abs(w) for n,w in days.get(d,{}).items() if abs(w)>1e-12} for d in signal.index}
        pair = study.ledger(OUT,phase,arm,frame,schedule,targets)
        if arm in SIDES:
            ref = pd.read_parquet(ANCHOR/f"{phase}_weeks.parquet",filters=[("arm","=",arm)]).set_index(["date","fee"])
            got = pair[0].set_index(["date","fee"])[FIELDS]
            np.testing.assert_allclose(got,ref.loc[got.index,FIELDS],rtol=0,atol=1e-12)
        pairs.append(pair)
    study.finish(OUT,phase,list(plans),pairs,lambda t,a:False,lambda t,a:False)
    path = OUT/f"{phase}_metrics.csv"
    t = pd.read_csv(path,dtype={"period":str})
    ann = t[t.period.eq("all")].set_index(["arm","fee"]).cagr
    wins, rows = {}, []
    w = pd.concat([v[0] for v in pairs])
    for s in selected:
        options = [s+"_"+a for a in RULES] if phase=="validation" else [lock["sides"][s]]
        ok = [a for a in options if pure_gate(t,a,s)]
        if ok:
            wins[s] = max(ok,key=lambda a:(ann.loc[a]-ann.loc[s]).min())
        for fee,g in w.groupby("fee"):
            weekly = g.pivot(index="date",columns="arm",values="net")
            for a in [a for a in plans if a.startswith(s+"_")]:
                rows.append(dict(arm=a,fee=fee,**stats.paired(weekly[a].to_numpy(),weekly[s].to_numpy())))
    pp = OUT/f"{phase}_pure_pairs.csv"
    save(pp,lambda p:pd.DataFrame(rows,columns=["arm","fee","mean_delta_bps","mean_lo_bps","mean_hi_bps","tail10_delta_bps","tail10_lo_bps","tail10_hi_bps"]).to_csv(p,index=False))
    dump("pure_lock.json" if phase=="validation" else "pure_history.json",dict(sides=wins,metrics=sha(path),fit=sha(OUT/"fit.json"),pairs=sha(pp)))


def publish(attempt):
    src = PARENT/"source"
    deps = [p for p in src.glob("*.py") if p.name!="weekly_policy_study.py"]
    deps.append(ANCHOR/"source/run_characteristic_books.py")
    files = [Path(k) for k in json.loads((PARENT/"manifest.json").read_text())["files"] if not Path(k).is_relative_to(src)]
    files.extend([PARENT/"fit.json",PARENT/"validation_events.parquet",*(PARENT/f"head_{s}.pt" for s in match.native.SEEDS),
                  *(ANCHOR/f"{ph}_{f}.parquet" for ph in ("validation","test") for f in ("events","weeks"))])
    study.publish("matched_single_sides",attempt,Path(__file__),ROOT/"docs/research_20261203_matched_single_sides_protocol.md",deps,files,
                  {"preflight":["ready.json"],"train":["fit.json",*[f"{s}_{n}.pt" for s in SIDES for n in match.native.SEEDS]],
                   "validation":["pure_lock.json","selection.json"],"history":["complete.json","pure_history.json"]},
                  prerequisite=["matched_opportunities_a001_history","announcement_drift_a001_history"])


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="publish":
        publish(sys.argv[2])
    else:
        {"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
