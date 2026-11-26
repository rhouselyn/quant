"""Compare explicit signal basket sizes with fixed legacy 20/10 execution."""
import copy
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from attention_followup import LegPool
from directional_three_seed import cache_path,stock_inputs
from directional_2018_experiment import groups_for
from replay_equal_weight_model_books import legacy_inputs,locked_history
from replay_kit_risk import paired

OUT=Path(__file__).resolve().parent
HASHES={}


def record(path):
    path=Path(path).resolve()
    if str(path) not in HASHES:
        with path.open("rb") as stream:
            HASHES[str(path)]=hashlib.file_digest(stream,"sha256").hexdigest()
    return HASHES[str(path)]


class BasketPool(LegPool):
    def __init__(self,long_count,short_count):
        super().__init__(False)
        self.long_count=long_count
        self.short_count=short_count

    def pool(self,h):
        assert h.shape[1]==self.long_count+self.short_count
        return torch.stack((h[:,:self.long_count].mean(1),h[:,self.long_count:].mean(1)),dim=1)


def check_pool():
    torch.manual_seed(42)
    original=LegPool(False)
    other=BasketPool(40,10)
    other.load_state_dict(original.state_dict())
    x=torch.randn(4,50,129)
    np.testing.assert_array_equal(original(x).detach().numpy(),other(x).detach().numpy())
    original(x).sum().backward()
    other(x).sum().backward()
    for a,b in zip(original.parameters(),other.parameters()):
        assert torch.equal(a.grad,b.grad)
    for nl,ns in ((40,20),(20,10)):
        model=BasketPool(nl,ns)
        assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in original.parameters())
        xx=torch.randn(3,nl+ns,129)
        perm=torch.cat((torch.randperm(nl),nl+torch.randperm(ns)))
        torch.testing.assert_close(model(xx),model(xx[:,perm]),atol=1e-6,rtol=1e-6)
    print("Pool split, parameter counts, original forward/gradients verified",flush=True)


def fit(x,y,w,vx,vy,seed,arm,ntrain,nl,ns,trace):
    primary=x[:ntrain]
    mu=primary.reshape(-1,129).mean(0)
    sd=primary.reshape(-1,129).std(0)+1e-6
    tx=torch.from_numpy((x-mu)/sd)
    vv=torch.from_numpy((vx-mu)/sd)
    target=torch.tensor(y>0,dtype=torch.float32)
    vtarget=torch.tensor(vy>0,dtype=torch.float32)
    weights=torch.tensor(w,dtype=torch.float32)
    torch.manual_seed(seed)
    head=BasketPool(nl,ns)
    opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01)
    best=np.inf
    for step in range(1,101):
        if step==11:
            head.proj.requires_grad_(False)
            frozen=[p.detach().clone() for p in head.proj.parameters()]
        opt.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(head(tx)[:,0],target,reduction="none")*weights).sum()/ntrain
        loss.backward()
        opt.step()
        with torch.no_grad():
            value=F.binary_cross_entropy_with_logits(head(vv)[:,0],vtarget).item()
        trace.append(dict(arm=arm,seed=seed,step=step,train_bce=float(loss),val_bce=value))
        if value<best:
            best,chosen,state=value,step,copy.deepcopy(head.state_dict())
    assert all(torch.equal(a,b) for a,b in zip(frozen,head.proj.parameters()))
    checkpoint=OUT/f"{arm}_{seed}.pt"
    torch.save(dict(state=state,mu=torch.from_numpy(mu),sd=torch.from_numpy(sd),
                    long_count=nl,short_count=ns),checkpoint)
    print(arm,seed,"step",chosen,"validation BCE",best,flush=True)
    return dict(arm=arm,seed=seed,step=chosen,val_bce=best,checkpoint=str(checkpoint),sha256=record(checkpoint))


def main():
    torch.set_num_threads(4)
    check_pool()
    for path in (__file__,"docs/research_20261118_bce_basket_sizes_protocol.md",
                 "scripts/attention_followup.py","scripts/directional_three_seed.py",
                 "scripts/directional_2018_experiment.py","scripts/replay_old_longshort_bce_loss.py",
                 "outputs/bce_final_audit_v1/audit.py","outputs/bce_final_audit_v1/calendar_signals.csv"):
        record(path)
    d,dates,old_baskets,old_gaps,complete,train=legacy_inputs()
    assert len(train)==473
    sig=pd.read_parquet("outputs/old_longshort_bce_loss_v1/report/signals.parquet")
    vi=dates.get_indexer(sig.query("split=='val'").date)
    select=vi[complete[vi]]
    assert len(vi)==133 and len(select)==123
    groups=groups_for(d,dates)

    def basket(t,nl,ns):
        result=groups[t][0][:nl],groups[t][1][:ns]
        assert tuple(map(len,result))==(nl,ns)
        return result

    def gap(t,pair):
        ids=np.r_[*pair]
        if not (d["valid"][t,ids]&np.isfinite(d["y"][t,ids])).all():
            return np.nan
        r=np.expm1(d["y"][t,ids])
        n=len(pair[0])
        return np.float32(r[:n].mean()+r[n:].mean()+.08/52)

    common_train=np.array([t for t in train if np.isfinite(gap(t,basket(t,40,20)))])
    common_val=np.array([t for t in select if np.isfinite(gap(t,basket(t,40,20)))])
    assert len(common_train)==426 and len(common_val)==120
    specs=[
        dict(name="t473_40x10",nl=40,ns=10,ln=40,sn=10,tr=train,va=select,reuse=True),
        dict(name="t473_20x10",nl=20,ns=10,ln=20,sn=10,tr=train,va=select,reuse=False),
        dict(name="t473_40x20_input",nl=40,ns=20,ln=40,sn=10,tr=train,va=select,reuse=False),
        dict(name="t426_40x10",nl=40,ns=10,ln=40,sn=10,tr=common_train,va=common_val,reuse=False),
        dict(name="t426_40x20",nl=40,ns=20,ln=40,sn=20,tr=common_train,va=common_val,reuse=False),
        dict(name="t426_20x10",nl=20,ns=10,ln=20,sn=10,tr=common_train,va=common_val,reuse=False)]
    active=set(np.random.default_rng(61118).choice(473,236,replace=False))
    active_dates={int(train[row]) for row in active}
    schema,metadata=[],{}
    for spec in specs:
        nl,ns,ln,sn=(spec[k] for k in ("nl","ns","ln","sn"))
        variants=[]
        for t in spec["tr"]:
            draws=[]
            if t in active_dates:
                seen={tuple(map(tuple,basket(t,ln,sn)))}
                rng=np.random.default_rng(np.random.SeedSequence([61118,int(t),1]))
                for _ in range(3):
                    target=tuple(pool[np.sort(rng.choice(len(pool),n,replace=False))]
                                 for pool,n in ((groups[t][0][:50],ln),(groups[t][1][:20],sn)))
                    label=gap(t,target)
                    key=tuple(map(tuple,target))
                    if key in seen or not np.isfinite(label):
                        continue
                    seen.add(key)
                    inputs=target
                    if (nl,ns)!=(ln,sn):
                        remaining=groups[t][1][:20][~np.isin(groups[t][1][:20],target[1])]
                        inputs=target[0],np.r_[target[1],remaining][:ns]
                    draws.append((inputs,label))
            variants.append(draws)
        meta={k:spec[k] for k in ("name","nl","ns","ln","sn","reuse")}
        meta.update(train_dates=dates[spec["tr"]].astype(str).tolist(),
                    validation_dates=dates[spec["va"]].astype(str).tolist(),
                    active_weeks=sum(int(t) in active_dates for t in spec["tr"]),
                    effective_augmented_weeks=sum(bool(row) for row in variants),
                    variants=sum(map(len,variants)))
        metadata[spec["name"]]=meta
        spec["variants"]=variants
        schema.append(meta)
    (OUT/"data_schema.json").write_text(json.dumps(schema,indent=2),encoding="utf8")
    traces,selections,identities=[],[],[]
    for seed in (42,43,44):
        record(cache_path(seed))
        with np.load(cache_path(seed)) as cache:
            z=cache["z"]
        for spec in specs:
            n=len(spec["tr"]); nl=spec["nl"]; ns=spec["ns"]
            base=np.stack([stock_inputs(z,t,basket(t,nl,ns))[2] for t in spec["tr"]])
            y=np.array([gap(t,basket(t,spec["ln"],spec["sn"])) for t in spec["tr"]],dtype=np.float32)
            vy=np.array([gap(t,basket(t,spec["ln"],spec["sn"])) for t in spec["va"]],dtype=np.float32)
            vx=np.stack([stock_inputs(z,t,basket(t,nl,ns))[2] for t in spec["va"]])
            assert np.isfinite(y).all() and np.isfinite(vy).all()
            ax,ay,aw=[],[],[]
            bw=np.ones(n)
            for row,(t,draws) in enumerate(zip(spec["tr"],spec["variants"])):
                if draws: bw[row]=.95
                for inputs,label in draws:
                    ax.append(stock_inputs(z,t,inputs)[2])
                    ay.append(label)
                    aw.append(.05/len(draws))
            assert ax and np.isclose(bw.sum()+sum(aw),n)
            for suffix,batch in (("plain",(base,y,np.ones(n))),
                                  ("fixed5",(np.concatenate([base,np.stack(ax)]),np.r_[y,ay],np.r_[bw,aw]))):
                arm=spec["name"]+"_"+suffix
                xx,yy,ww=batch
                def hash_array(*items):
                    h=hashlib.sha256()
                    for item in items:
                        a=np.ascontiguousarray(item)
                        h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
                    return h.hexdigest()
                identities.append(dict(arm=arm,seed=seed,supervision=hash_array(yy,ww,vy),
                                       base_inputs=hash_array(base),train_weeks=n,val_weeks=len(vy),
                                       train_baskets=len(xx),weight_sum=float(ww.sum())))
                if spec["reuse"]:
                    parent=Path("outputs")/("bce_resample_steps_v1" if suffix=="plain" else "bce_resample_low_grid_v1")
                    stem="plain" if suffix=="plain" else "fixed_5"
                    cp=parent/f"{stem}_{seed}.pt"
                    record(parent/"validation_lock.json")
                    expected=json.loads((parent/"validation_lock.json").read_text(encoding="utf8"))
                    chosen=next(r for r in expected["selections"] if r["arm"]==stem and r["seed"]==seed)
                    saved=torch.load(cp,weights_only=True)
                    np.testing.assert_array_equal(saved["mu"].numpy(),base.reshape(-1,129).mean(0))
                    np.testing.assert_array_equal(saved["sd"].numpy(),base.reshape(-1,129).std(0)+1e-6)
                    selections.append(dict(arm=arm,seed=seed,step=chosen["step"],val_bce=chosen["val_bce"],
                                           checkpoint=str(cp),sha256=record(cp)))
                else:
                    selections.append(fit(xx,yy,ww,vx,vy,seed,arm,n,nl,ns,traces))
    pd.DataFrame(traces).to_csv(OUT/"training_loss.csv",index=False)
    pd.DataFrame(identities).to_csv(OUT/"training_identity.csv",index=False)
    ident=pd.DataFrame(identities)
    for suffix in ("plain","fixed5"):
        for seed in (42,43,44):
            a=ident.query("seed==@seed").set_index("arm")
            assert a.at["t473_40x10_"+suffix,"supervision"]==a.at["t473_40x20_input_"+suffix,"supervision"]
    (OUT/"validation_lock.json").write_text(json.dumps(dict(selections=selections,metadata=metadata,hashes=HASHES.copy()),indent=2),encoding="utf8")
    print("All 30 new heads trained. Validation locked before test",flush=True)
    prior=Path("outputs/bce_final_audit_v1/calendar_signals.csv")
    record(prior)
    test_ref=pd.read_csv(prior,parse_dates=["date"]).set_index("date")
    ti=dates.get_indexer(test_ref.index)
    assert len(ti)==295 and (ti>=0).all()
    predictions={}
    for seed in (42,43,44):
        with np.load(cache_path(seed)) as cache: z=cache["z"]
        for spec in specs:
            x=torch.from_numpy(np.stack([stock_inputs(z,t,basket(t,spec["nl"],spec["ns"]))[2] for t in ti]))
            for suffix in ("plain","fixed5"):
                arm=spec["name"]+"_"+suffix
                row=next(r for r in selections if r["arm"]==arm and r["seed"]==seed)
                assert record(row["checkpoint"])==row["sha256"]
                cp=torch.load(row["checkpoint"],weights_only=True)
                head=BasketPool(spec["nl"],spec["ns"]).eval()
                head.load_state_dict(cp["state"])
                with torch.no_grad():
                    pred=head((x-cp["mu"])/cp["sd"])[:,0].numpy()
                predictions.setdefault(arm,[]).append(pred)
    signals=pd.DataFrame({arm:np.mean(parts,axis=0) for arm,parts in predictions.items()},index=test_ref.index)
    np.testing.assert_allclose(signals.t473_40x10_plain,test_ref.unaugmented,atol=1e-6,rtol=1e-6)
    np.testing.assert_array_equal(signals.t473_40x10_fixed5.gt(0),test_ref.fixed_5.gt(0))
    signals.to_csv(OUT/"signals.csv")
    frame,schedule,_=locked_history()
    common=schedule.loc[schedule.date.isin(signals.index)]
    scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d["symbols"],score=d["score"][dates.get_loc(day)]))
                      for day in common.date],ignore_index=True)
    source=frame.loc[frame.date.isin(common.date)].merge(scores.rename(columns={"score":"score_long"}),
                              on=["date","symbol"],how="left",validate="one_to_one")
    source["score_short"]=source.score_long
    audit=runpy.run_path("outputs/bce_final_audit_v1/audit.py")
    rows,weeks=[],[]
    for arm in signals:
        for rule in ("wide","full"):
            shares=pd.Series(np.where(signals[arm]>0,.7,.4),index=signals.index) if rule=="wide" else signals[arm].gt(0).astype(float)
            for fee,borrow in ((10,.0835),(30,.12)):
                w,_=audit["independent"](source,common,20,shares,fee,borrow)
                case=dict(arm=arm,rule=rule,fee=fee)
                rows.append(dict(**case,**audit["stats"](w,common)))
                weeks.append(w.assign(**case))
        print("Replayed",arm,flush=True)
    metrics=pd.DataFrame(rows)
    book=pd.concat(weeks,ignore_index=True)
    assert len(metrics)==48 and len(book)==48*295
    assert not book.duplicated(["arm","rule","fee","date"]).any()
    old=pd.read_csv("outputs/bce_final_audit_v1/final_metrics.csv").query("model=='old_scores' and long_slots==20 and scenario=='main'")
    for arm,ref in (("t473_40x10_plain","unaugmented"),("t473_40x10_fixed5","fixed_5")):
        merged=metrics.query("arm==@arm").merge(old.query("arm==@ref"),on=["rule","fee"],validate="one_to_one")
        np.testing.assert_allclose(merged.annual_calendar_x,merged.annual_calendar_y,atol=1e-12,rtol=0)
    pairs=[]
    matrix=book.pivot(index=["date","rule","fee"],columns="arm",values="net")
    comparisons=[
        ("t426_40x20","t426_40x10"),("t426_20x10","t426_40x10"),
        ("t473_20x10","t473_40x10"),("t473_40x20_input","t473_40x10"),
        ("t426_40x10","t473_40x10")]
    for suffix in ("plain","fixed5"):
        for candidate,control in comparisons:
            a,b=candidate+"_"+suffix,control+"_"+suffix
            for (rule,fee),g in matrix.groupby(["rule","fee"]):
                pairs.append(dict(arm=a,control=b,rule=rule,fee=fee,**paired(g[a].to_numpy(),g[b].to_numpy())))
    metrics.to_csv(OUT/"metrics.csv",index=False)
    book.to_parquet(OUT/"weekly.parquet",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"paired.csv",index=False)
    flips=[]
    for arm in signals:
        ref="t426_40x10_"+arm.rsplit("_",1)[-1] if arm.startswith("t426") else "t473_40x10_"+arm.rsplit("_",1)[-1]
        changed=signals[arm].gt(0).ne(signals[ref].gt(0))
        flips.append(dict(arm=arm,control=ref,weeks=int(changed.sum()),dates=signals.index[changed].astype(str).tolist()))
    (OUT/"direction_changes.json").write_text(json.dumps(flips,indent=2),encoding="utf8")
    (OUT/"inputs.json").write_text(json.dumps(HASHES,indent=2),encoding="utf8")
    print(metrics.query("rule=='full'")[["arm","fee","annual_calendar","max_drawdown","sharpe"]].to_string(index=False),flush=True)
    print("Completed basket-size matched comparisons, original baseline and 295-week ledgers verified",flush=True)


if __name__=="__main__":
    main()
