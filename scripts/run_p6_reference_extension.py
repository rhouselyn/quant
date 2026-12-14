"""Extend the already registered P6 and fixed-five reference without selecting any strategy."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import weekly_policy_study as study
from run_cross_rank_expert import FEATURES, save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
REGISTER = ROOT/"docs/evidence/20261123_combination_baseline/manifest.json"
LIB = ROOT/"outputs/optimizer_activation_v1/frozen_source"
LEGACY = ROOT/"outputs/legacy_extension_v1/a001"
DATA = ROOT/"outputs/weekly_extension_v1/a001"
SNAP = DATA/"snapshot"
PRIOR = ROOT/"outputs/side_reserve_v1/a001"
EXTRA_TWO = ROOT/"outputs/reserve_extension_v1/a001"
SPEC = ROOT/"outputs/p6_muon_seeds_v1/specs.json"
QA = ROOT/"outputs/short_extension_scores_v1/a002/source"
DAYS = pd.date_range("2026-10-09","2026-11-20",freq="W-FRI")
KEY = ["date","symbol"]
METRICS = ["net","gross_ret","trading_cost","borrow_cost","turnover","long_w","short_w"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def specs():
    return {r["seed"]:r for r in read(SPEC) if r["arm"]=="P6_MUON_SQRELU"}


def activate():
    sys.path[:0] = [str(LIB/"scripts"),str(LIB/"src")]
    os.chdir(ROOT)


def preflight():
    reg = read(REGISTER)
    assert reg["id"]=="p6-linear-old-bce-v1" and reg["ranking_seeds"]==[42,43,44,45,46]
    assert len(reg["files"])==72 and all(sha(ROOT/k)==h for k,h in reg["files"].items())
    old = read(LEGACY/"complete.json")
    assert len(old["encoders"])==3
    assert read(DATA/"complete.json")["snapshot"]==sha(SNAP/"manifest.json")
    for item in reg["stock_members"]:
        s = specs()[item["seed"]]
        lock = read(Path(s["lock"]))
        assert Path(s["lock"])==ROOT/item["selection"] and Path(s["run"])==ROOT/item["run"]
        for side in ("long","short"):
            assert item[side+"_epochs"]==lock[side+"_epochs"]
        cp = ROOT/item["linear_heads"]
        chosen = read(cp.parent/"validation_lock.json")
        assert chosen["heads_sha256"]==sha(cp)
        assert item["linear_epochs"]=={k:v["epoch"] for k,v in chosen["selections"].items()}
    dump("ready.json",dict(identity=sha(REGISTER),frozen=len(reg["files"]),legacy=sha(LEGACY/"complete.json"),
                           snapshot=sha(SNAP/"manifest.json")))


def score(seed):
    activate()
    import score_dataset_standard as orig
    spec = specs()[seed]
    run = Path(spec["run"])
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    pre = read(run/"preprocessing.json")
    assert orig.financial_run_identity(run,cfg,pre)==read(run/"distribution.json")
    lock = read(Path(spec["lock"]))
    epochs = orig.members(run,cfg,Path(spec["lock"]))
    assert epochs==lock["epochs"] and cfg["feature_names"]==FEATURES
    cfg.update(cache_path=str(SNAP/"weekly.parquet"),market_path=str(SNAP/"market_features.csv"),
               universe_path=str(SNAP/"universe.csv"),scores_only=True,frozen_preprocessing=pre)
    assert not cfg.get("industry_ids_path")
    torch.set_num_threads(2)
    data = orig.arrays(cfg)
    ix = pd.DatetimeIndex(data[6]).get_indexer(DAYS)
    assert min(ix)>=0 and np.all(np.diff(ix)==1)
    model = orig.build_model(cfg,data[8],data[9]).cpu().eval()
    parts = []
    for epoch in epochs:
        model.load_state_dict(torch.load(run/f"epoch_{epoch}.pt",map_location="cpu",weights_only=True))
        v = orig.predict(model,data,cfg,ix[0],ix[-1]+1,torch.device("cpu"))
        parts.append(v[orig.score_columns(v)].assign(epoch=epoch))
    f = pd.concat(parts,ignore_index=True)
    f["date"] = pd.to_datetime(f.date)
    old = pd.read_parquet(spec["test_scores"])
    old["date"] = pd.to_datetime(old.date)
    key = KEY+["epoch"]
    a = f[f.date.isin(DAYS[:3])].set_index(key).sort_index()
    b = old[old.date.isin(DAYS[:3])].set_index(key).sort_index()
    assert a.index.equals(b.index) and a.available.equals(b.available)
    errors = {}
    for col in ("score","mu_log","scale_log"):
        np.testing.assert_allclose(a[col],b[col],rtol=1e-4,atol=2e-5,equal_nan=True)
        errors[col] = float((a[col]-b[col]).abs().max())
    path = OUT/f"s{seed}.parquet"
    save(path,lambda p:f.to_parquet(p,index=False))
    dump(f"s{seed}.json",dict(rows=len(a),errors=errors,score=sha(path)))


def execution():
    import run_short_extension_scores as old
    old.OUT = OUT
    old.execution()


def directions():
    import rank_risk_parent as rank
    reg = read(REGISTER)
    scores, embeddings, heads = [],[],[]
    for item in reg["bce_members"]:
        s = item["seed"]
        p = LEGACY/f"s{s}.npz"
        assert sha(p)==read(LEGACY/f"s{s}.json")["sha256"]
        with np.load(p) as f:
            np.testing.assert_array_equal(f["dates"],DAYS)
            if scores:
                np.testing.assert_array_equal(f["available"],mask)
                np.testing.assert_array_equal(f["symbols"],symbols)
            mask,symbols = f["available"],f["symbols"]
            scores.append(rank.standard_scores(f["score"],mask))
            embeddings.append(f["z"])
        heads.append(torch.load(ROOT/item["head"],map_location="cpu",weights_only=True))
    groups = [(l[:40],s[:10]) for l,s in rank.groups_for(dict(available=mask,symbols=symbols,score=np.mean(scores,axis=0)),DAYS)]
    assert all(len(l)==40 and len(s)==10 for l,s in groups)
    logits = []
    with torch.inference_mode():
        for z,c in zip(embeddings,heads):
            x = torch.from_numpy(np.stack([rank.stock_inputs(z,i,g)[2] for i,g in enumerate(groups)]))
            model = rank.LegPool(False).eval()
            model.load_state_dict(c["state"])
            logits.append(model((x-c["mu"])/c["sd"]).flatten().numpy())
    signal = pd.DataFrame(np.stack(logits,axis=1),index=DAYS,columns=["s42","s43","s44"])
    signal["fixed_5"] = np.mean(logits,axis=0)
    ref = pd.read_csv(EXTRA_TWO/"signals.csv",parse_dates=["date"]).set_index("date").fixed_5
    np.testing.assert_allclose(signal.fixed_5.loc[ref.index],ref,atol=2e-5,rtol=1e-4)
    np.testing.assert_array_equal(signal.fixed_5.loc[ref.index]>0,ref>0)
    return signal


def rank_seed(frame,side,head):
    direction,n,depth = (1,20,100) if side=="long" else (-1,10,50)
    col = "score_"+side
    pool = frame[np.isfinite(frame.score_long)&np.isfinite(frame.score_short)]
    if side=="short":
        liquid = pool[pool.amount.gt(0)&np.isfinite(pool.amount)]
        pool = liquid[liquid.amount.rank(pct=True).gt(.6)&liquid.short_ok]
    pool = pool.sort_values([col,"symbol"],ascending=[side=="short",True])
    top = pool.head(depth).copy()
    if len(top):
        b = direction*top[col].to_numpy(float)
        x = np.column_stack((top[FEATURES],b,np.arange(1,len(b)+1)/len(b),b-b[min(n,len(b))-1]))
        assert np.isfinite(x).all()
        center,scale = head["center"].numpy(),head["scale"].numpy()
        v = torch.tensor((x-center)/scale,dtype=torch.float32)
        score = torch.nn.functional.linear(v,head["state"]["0.weight"],head["state"]["0.bias"]).flatten()
        top["priority"] = b+.25*score.tanh().numpy()
        top = top.sort_values(["priority","symbol"],ascending=[False,True])
    names = [*top.symbol,*pool.symbol.iloc[depth:]]
    return pd.Series(np.arange(len(names),dtype=np.int64),index=pd.Index(names,name="symbol"))


def combine_orders():
    activate()
    from quant_mvp.financial_scoring import fuse_probability_epochs
    frame = pd.read_parquet(OUT/"execution.parquet",columns=KEY+["amount","short_ok"])
    assert sha(OUT/"execution.parquet")==read(OUT/"execution.json")["frame"]
    features = pd.read_parquet(SNAP/"weekly.parquet",columns=KEY+FEATURES,filters=[("date","in",DAYS.tolist())])
    base = frame.merge(features,on=KEY,validate="one_to_one")
    allr = {}
    for item in read(REGISTER)["stock_members"]:
        s = item["seed"]
        p = OUT/f"s{s}.parquet"
        assert sha(p)==read(OUT/f"s{s}.json")["score"]
        raw = pd.read_parquet(p)
        head = torch.load(ROOT/item["linear_heads"],weights_only=True,map_location="cpu")
        data = base.copy()
        for side in ("long","short"):
            f = fuse_probability_epochs(raw,item[side+"_epochs"])[KEY+["score"]].copy()
            v = f.score.astype(float)
            f["score_"+side] = v.groupby(f.date).transform(lambda g:(g-g.mean())/(g.std(ddof=0)+1e-12))
            data = data.merge(f.drop(columns="score"),on=KEY,validate="one_to_one")
        for d,g in data.groupby("date"):
            for side in ("long","short"):
                allr.setdefault((d,side),[]).append(rank_seed(g,side,head[side]).rename(s))
    ref = pd.read_parquet(study.ORDERS/"test"/study.TAG/"ranks.parquet",
                          filters=[("long_n","=",0),("date","in",DAYS[:3].tolist())])
    out = []
    for (d,side),ranks in allr.items():
        f = pd.concat(ranks,axis=1)
        assert f.notna().all().all() and f.index.is_unique
        f["sum_rank"] = f.sum(axis=1)
        f = f.reset_index().sort_values(["sum_rank","symbol"])
        n = 20 if side=="long" else 10
        if d in DAYS[:3]:
            expected = ref[ref.date.eq(d)&ref.side.eq(side)].sort_values(["mean_rank","symbol"])
            assert set(expected.symbol)==set(f.symbol)
            assert list(expected.symbol.head(n))==list(f.symbol.head(n)),(d,side)
        out.append(f.head(n).assign(date=d,side=side,position=np.arange(min(n,len(f)))+1))
    return pd.concat(out,ignore_index=True)


def orders():
    torch.set_num_threads(1)
    sig = directions()
    ranks = combine_orders()
    save(OUT/"signals.csv",lambda p:sig.rename_axis("date").to_csv(p))
    save(OUT/"orders.parquet",lambda p:ranks.to_parquet(p,index=False))
    dump("orders.json",dict(signals=sha(OUT/"signals.csv"),ranks=sha(OUT/"orders.parquet"),bridge=3))


def verify_week(rows,w,fee,prev):
    g = rows[rows.filled.gt(0)]
    holdings = {(r.side,r.symbol):r.filled for r in g.itertuples()}
    returns = {(r.side,r.symbol):(r.asset_r if np.isfinite(r.asset_r) else 0) for r in g.itertuples()}
    turnover = sum(abs(holdings.get(k,0.)-prev.get(k,0.)) for k in set(prev)|set(holdings))
    gross = sum(s*wgt*returns[s,n] for (s,n),wgt in holdings.items())
    long,short = [sum(wgt for (s,n),wgt in holdings.items() if s==sign) for sign in (1,-1)]
    cost = turnover*fee/10000
    borrow = short*{10:.0835,30:.12}[fee]*(w.exit_at-w.entry_at).total_seconds()/86400/365
    net = gross-cost-borrow
    values = [net,gross,cost,borrow,turnover,long,short]
    err = max(abs(a-getattr(w,k)) for a,k in zip(values,METRICS))
    assert err<1e-12
    return err,{k:v*(1+returns[k])/(1+net) for k,v in holdings.items()}


def replay():
    import rank_risk_parent as parent
    info = read(OUT/"orders.json")
    for f,h in (("signals.csv",info["signals"]),("orders.parquet",info["ranks"])):
        assert sha(OUT/f)==h
    sig = pd.read_csv(OUT/"signals.csv",parse_dates=["date"]).set_index("date").fixed_5
    ranks = pd.read_parquet(OUT/"orders.parquet")
    old = pd.read_parquet(PRIOR/"test_events.parquet",filters=[("arm","=","BASE")])
    prev = {d:{(r.side,r.symbol):r.desired for r in g.itertuples()} for d,g in old.groupby("date")}
    extra = pd.read_parquet(EXTRA_TWO/"orders.parquet",filters=[("arm","=","BASE")])
    past = {d:{(r.side,r.symbol):r.desired for r in g.itertuples()} for d,g in extra.groupby("date")}
    for d,z in sig.items():
        side,s,n = ("long",1,20) if z>0 else ("short",-1,10)
        proposed = {(s,r):1/n for r in ranks[ranks.date.eq(d)&ranks.side.eq(side)].symbol}
        if d in DAYS[:3]:
            assert proposed==past[d]
            if d in prev:
                assert proposed==prev[d]
        prev[d] = proposed
    before = pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet")
    full = pd.concat((before[before.date<DAYS[0]],pd.read_parquet(OUT/"execution.parquet")),ignore_index=True)
    schedule = full[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    assert len(schedule)==301
    np.testing.assert_array_equal(schedule.exit_at.iloc[:-1],schedule.entry_at.iloc[1:])
    ledgers = []
    for fee,borrow in ((10,.0835),(30,.12)):
        v,events = parent.replay(full,schedule.date,(20,10,0.,0.),fee,borrow,
                                 target_picker=lambda g,*_:prev[g.date.iloc[0]])
        ledgers.append(v.merge(schedule,on="date",validate="one_to_one").assign(arm="BASE",fee=fee))
        if fee==10:
            e = events.assign(arm="BASE")
    w = pd.concat(ledgers,ignore_index=True)
    first = pd.read_parquet(PRIOR/"test_weeks.parquet",filters=[("arm","=","BASE")])
    second = pd.read_csv(EXTRA_TWO/"extension_weeks.csv",parse_dates=["date"])
    reference = pd.concat((first,second[second.arm=="BASE"])).set_index(["fee","date"]).sort_index()
    assert len(reference)==594 and reference.index.is_unique
    got = w.set_index(["fee","date"]).sort_index().loc[reference.index]
    np.testing.assert_allclose(got[METRICS],reference[METRICS],rtol=0,atol=1e-12)
    errors = []
    events = {d:g for d,g in e.groupby("date")}
    for fee,v in w.groupby("fee"):
        drift = {}
        for day in v.sort_values("date").itertuples():
            err,drift = verify_week(events.get(day.date,e.iloc[:0]),day,fee,drift)
            errors.append(err)
    tail = w[w.date.isin(DAYS[3:])]
    comp = tail.groupby("fee").net.agg(lambda a:(1+a).prod()-1)
    for name,f in (("weeks",w),("events",e)):
        save(OUT/f"{name}.parquet",lambda p:f.to_parquet(p,index=False))
    save(OUT/"four_weeks.csv",lambda p:tail.to_csv(p,index=False))
    dump("complete.json",dict(prefix=297,new=4,cost_weeks=len(errors),max_abs_error=max(errors),compound=comp.to_dict(),
                              files={n:sha(OUT/n) for n in ("weeks.parquet","events.parquet","four_weeks.csv","signals.csv","orders.parquet")}))


def reuse():
    first = ROOT/"outputs/p6_reference_extension_v1/a001"
    decision = read(first/"orders.json")
    names = {"signals.csv":decision["signals"],"orders.parquet":decision["ranks"],
             "execution.parquet":read(first/"execution.json")["frame"]}
    for n,h in names.items():
        assert sha(first/n)==h
    for n in [*names,"execution.json","orders.json","ready.json"]:
        save(OUT/n,lambda p:shutil.copyfile(first/n,p))
    dump("reused.json",dict(previous=str(first),previous_manifest=sha(first/"manifest.json"),files=names))


def publish(attempt):
    if attempt=="a002":
        first = ROOT/"outputs/p6_reference_extension_v1/a001"
        required = [first/n for n in ("manifest.json","orders.json","signals.csv","orders.parquet","execution.json","execution.parquet","ready.json")]
        required.extend(PRIOR/f"test_{k}.parquet" for k in ("weeks","events"))
        required.extend(EXTRA_TWO/k for k in ("orders.parquet","extension_weeks.csv"))
        study.publish("p6_reference_extension",attempt,Path(__file__),ROOT/"docs/research_20261203_p6_reference_extension_protocol.md",
                      [first/"source"/n for n in ("run_cross_rank_expert.py","rank_risk_parent.py")]+
                      [ROOT/"docs/research_20261203_p6_reference_extension_replay_a002.md"],required,
                      {"reuse":["reused.json","signals.csv","orders.parquet","execution.parquet"],"replay":["complete.json","four_weeks.csv"]},
                      prerequisite="p6_reference_extension_a001_orders")
        return
    reg = read(REGISTER)
    inputs = [REGISTER,SPEC,LEGACY/"manifest.json",DATA/"complete.json",SNAP/"manifest.json",
              *(ROOT/k for k in reg["files"]),*(PRIOR/f"test_{k}.parquet" for k in ("events","weeks")),
              *(EXTRA_TWO/k for k in ("signals.csv","orders.parquet","extension_weeks.csv","complete.json")),
              *(SNAP/k for k in ("weekly.parquet","market_features.csv","universe.csv")),
              DATA/"raw.parquet",DATA/"hfq.parquet",ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet"]
    for s in specs().values():
        run = Path(s["run"])
        inputs.extend((run/"training_state.pt",run/"distribution.json",Path(s["test_scores"]),Path(s["test_scores"]).with_suffix(".json")))
    for directory in (ROOT/"data/margin_eligibility",ROOT/"data/margin_eligibility_sse_short"):
        inputs.extend(directory.glob("*Q*.json"))
    for library in (LIB,ROOT/"outputs/m6_history_v1/source/f4ee7fd25745fbe5"):
        for folder in ("src","scripts"):
            inputs.extend((library/folder).rglob("*.py"))
    steps = {"preflight":["ready.json"],**{f"s{s}":[f"s{s}.json",f"s{s}.parquet"] for s in specs()},
             "execution":["execution.parquet","execution.json"],"orders":["orders.json","signals.csv","orders.parquet"],
             "replay":["complete.json","four_weeks.csv"]}
    study.publish("p6_reference_extension",attempt,Path(__file__),ROOT/"docs/research_20261203_p6_reference_extension_protocol.md",
                  [p for p in QA.glob("*.py") if p.name!="weekly_policy_study.py"],inputs,steps,
                  prerequisite=["legacy_extension_a001_verify","weekly_extension_a001_verify"])


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="publish":
        publish(sys.argv[2])
    elif stage in [f"s{s}" for s in range(42,47)]:
        score(int(stage[1:]))
    else:
        {"preflight":preflight,"execution":execution,"orders":orders,"replay":replay,"reuse":reuse}[stage]()
