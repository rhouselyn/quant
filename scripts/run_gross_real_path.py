"""Replay dated signals and baskets, fit exposure policies on real accounts."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT/"outputs/gross_real_path_v1/a001"
PARENT = ROOT/"outputs/gross_window_control_v1/a001"
VECTORS = ROOT/"outputs/bce_old_roster_vectors_v1"
DIRECTION = ROOT/"outputs/direction_head_v1/a001"
B0 = ROOT/"outputs/linear_seed_ensemble_v1/orders"
SPLITS = ("early", "locked")
SEEDS = (42,43,44)


def side_scores(phase, calendar):
    import rank_risk_parent as parent
    dates = calendar.dropna().index
    scores = []
    with torch.inference_mode():
        for seed in SEEDS:
            if phase == "validation":
                x = torch.load(DIRECTION/f"val_{seed}.pt", weights_only=True)
            else:
                assert pd.DatetimeIndex(json.loads((VECTORS/"dates.json").read_text())["test"]).equals(dates)
                with np.load(VECTORS/f"old_s{seed}_data.npz") as cache:
                    x = torch.from_numpy(cache["hx"])
            cp = torch.load(ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{seed}.pt", weights_only=True)
            head = parent.LegPool(False).eval()
            head.load_state_dict(cp["state"])
            assert len(x)==len(dates)
            scores.append(head((x-cp["mu"])/cp["sd"]).flatten().numpy())
    logits = pd.Series(np.mean(scores,axis=0),index=dates)
    np.testing.assert_allclose(logits,calendar.dropna(),atol=2e-6,rtol=0)
    np.testing.assert_array_equal(logits>0,calendar.dropna()>0)
    return logits.reindex(calendar.index)


def rebuild(phase):
    import weekly_policy_study as study
    import rank_risk_parent as parent
    import run_gross_window_control as old
    from run_cross_rank_expert import sha,save
    cal=study.calendar(phase)
    logits=side_scores(phase,cal)
    frame,schedule,names=study.phase_inputs(phase,cal)
    source=pd.read_parquet(B0/phase/"direct/L20.parquet")
    longs={d:[s for _,s in parent.pick_targets(g,20,0,1.,0.)] for d,g in source.groupby("date")}
    records=[];plans={};rows=[]
    groups={d:g.set_index("symbol") for d,g in frame.groupby("date")}
    signs=np.where(logits.isna(),0,np.where(logits>0,1,-1))
    for day,sign in zip(cal.index,signs):
        targets={}
        stocks={}
        for side,cap,basket in ((1,20,longs[day]),(-1,10,names.get((day,"short"),[])[:10])):
            for rank,symbol in enumerate(basket,1):
                records.append((day,side,rank,symbol))
                if side!=sign:continue
                prefix="long" if side==1 else "short"
                tick=groups[day].loc[symbol]
                key=(side,symbol)
                targets[key]=1/cap
                ret=tick[prefix+"_r"]
                stocks[key]=(float(tick[prefix+"_entry"])/cap,float(ret) if np.isfinite(ret) else 0.)
        plans[day]=targets
        rows.append(stocks)
    orders=pd.DataFrame(records,columns=["date","side","rank","symbol"])
    path=old.BASE/f"{phase}_orders.parquet"
    receipt=old.read(old.BASE/f"{phase}.json")
    assert sha(path)==receipt["files"][path.name]
    keys=["date","side","rank"]
    ordered=lambda f:f.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(orders),ordered(pd.read_parquet(path)),check_dtype=False)
    clock=frame.groupby("date")[["decision_at","entry_at","exit_at","borrow_days"]].first().reindex(cal.index)
    clock["known"]=frame.groupby("date").label_available_at.max().reindex(cal.index).fillna(clock.exit_at)
    def subset(index):
        c=clock.iloc[index]
        timestamps=[pd.DatetimeIndex(c[k]).asi8 for k in ("decision_at","entry_at","exit_at","known")]
        return old.compile_book(c.index,*timestamps,c.borrow_days.to_numpy(),signs[index],[rows[i] for i in index])
    return dict(frame=frame,clock=clock,logits=logits,subset=subset,plans=plans,orders=orders)


def panels():
    early=rebuild("validation")
    late=rebuild("test")
    def split(train,test,index):
        first=test["clock"].decision_at.iloc[index[0]]
        train_ids=np.flatnonzero(train["clock"].known.lt(first))
        if train is test: assert max(train_ids)<min(index)
        return train["subset"](train_ids),test["subset"](index),test
    late_ids=np.arange(len(late["clock"]))
    assert len(early["clock"])==153 and len(late_ids)==295
    return {"early":split(early,late,late_ids),"locked":split(late,late,late_ids[104:])},(early,late)


def run(stage):
    from run_cross_rank_expert import save,sha
    import run_gross_window_control as old
    import rank_risk_parent as parent
    torch.set_num_threads(1)
    data,sources=panels()
    def dump(name,value):
        save(OUT/name,lambda p:p.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8"))
    params=old.library()
    if stage=="preflight":
        counts={}
        for phase,source in zip(("validation","test"),sources):
            b=source["subset"](np.arange(len(source["clock"])))
            path=old.BASE/f"{phase}_weeks.parquet"
            assert sha(path)==old.read(old.BASE/f"{phase}.json")["files"][path.name]
            ref=pd.read_parquet(path)
            for fee in old.FEES:
                net,_,turn,_=old.simulate(b,params[:1],fee,fixed=1.)
                expected=ref[ref.fee==fee].set_index("date").loc[b["dates"]]
                np.testing.assert_allclose(np.c_[net[:,0],turn[:,0]],expected[["net","turnover"]],rtol=0,atol=1e-12)
            clock=source["clock"].assign(logit=source["logits"],side=b["signs"])
            save(OUT/f"{phase}_clock.parquet",lambda p:clock.to_parquet(p))
            save(OUT/f"{phase}_orders.parquet",lambda p:source["orders"].to_parquet(p,index=False))
        for name,(train,test,_) in data.items():
            counts[name]=dict(train=len(train["dates"]),test=len(test["dates"]),start=str(test["dates"][0].date()),
                              last_train=str(train["dates"][-1].date()),train_sides=[int((train["signs"]==v).sum()) for v in (1,-1,0)])
        tiny=params[:64]
        fit=lambda state,stop:old.search([data["locked"][0]],tiny,state,stop)
        init=lambda:dict(next=0,best={})
        assert fit(init(),64)==fit(json.loads(json.dumps(fit(init(),32))),64)
        dump("ready.json",counts)
    elif stage=="train":
        result={}
        for name,(book,_,_) in data.items():
            file=name+"_state.json"
            identity=sha(OUT/"manifest.json")
            state=old.read(OUT/file) if (OUT/file).exists() else dict(next=0,best={},manifest=identity)
            assert state["manifest"]==identity
            result[name]=old.search([book],params,state,len(params),lambda v:dump(file,v))["best"]
        dump("fit.json",result)
    elif stage=="evaluate":
        fit=old.read(OUT/"fit.json");weekly=[];metrics=[];errors=[]
        for name,(_,book,source) in data.items():
            for fee in old.FEES:
                for a in ["FULL","HALF",*old.ARMS]:
                    beta=np.array(fit[name][a]["beta"]) if a in old.ARMS else params[0]
                    direct=old.simulate(book,beta,fee,fixed={"FULL":1.,"HALF":.5}.get(a))
                    runs={a:direct}
                    if a in old.ARMS:
                        fixed=np.average(direct[1][:,0],weights=book["mass"])
                        runs[a+"_MATCH"]=old.simulate(book,beta,fee,fixed=fixed)
                    for label,values in runs.items():
                        net,g,turn,dd=values
                        m=old.metrics(book,*values)
                        metrics.append(dict(split=name,fee=fee,arm=label,**m))
                        pos={d:{k:w*size for k,w in source["plans"][d].items()} for d,size in zip(book["dates"],g[:,0])}
                        reference,_=parent.replay(source["frame"],book["dates"],(20,10,0.,0.),fee,.12 if fee==30 else .0835,
                                                  target_picker=lambda group,*_:pos[group.date.iloc[0]])
                        err=np.max(np.abs(reference[["net","turnover"]].to_numpy()-np.c_[net[:,0],turn[:,0]]))
                        assert err<1e-12
                        if label.endswith("_MATCH"):assert abs(m["gross"]-old.metrics(book,*direct)["gross"])<1e-12
                        errors.append(float(err))
                        weekly.append(pd.DataFrame(dict(split=name,fee=fee,arm=label,date=book["dates"],side=book["signs"],
                               multiplier=g[:,0],net=net[:,0],turnover=turn[:,0],dd=dd[:,0],gross=g[:,0]*book["mass"])))
        save(OUT/"metrics.csv",lambda p:pd.DataFrame(metrics).to_csv(p,index=False))
        save(OUT/"weeks.parquet",lambda p:pd.concat(weekly).to_parquet(p,index=False))
        dump("complete.json",dict(books=len(metrics),max_error=max(errors),files={n:sha(OUT/n) for n in ("metrics.csv","weeks.parquet","fit.json","ready.json")}))
    else:raise ValueError(stage)


if __name__=="__main__":
    if sys.argv[1]=="publish":
        sys.path[:0]=[str(PARENT/"source"),str(ROOT/"outputs/research_worker_v1/host_a003")]
        import weekly_policy_study as study
        import run_gross_window_control as old
        inputs=[VECTORS/"dates.json"]
        for s in SEEDS:
            inputs.extend([DIRECTION/f"val_{s}.pt",VECTORS/f"old_s{s}_data.npz",ROOT/f"outputs/bce_resample_low_grid_v1/fixed_5_{s}.pt"])
        for ph in ("validation","test"):
            inputs.extend([old.BASE/f"{ph}.json",old.BASE/f"{ph}_weeks.parquet",old.BASE/f"{ph}_orders.parquet",B0/ph/"direct/L20.parquet"])
        study.publish("gross_real_path","a001",Path(__file__),ROOT/"docs/research_20261212_gross_real_protocol.md",
                      [PARENT/"source"/n for n in ("run_gross_window_control.py","rank_risk_parent.py","run_cross_rank_expert.py")],inputs,
                      dict(preflight=["ready.json","validation_clock.parquet","test_clock.parquet","validation_orders.parquet","test_orders.parquet"],
                           train=["fit.json","early_state.json","locked_state.json"],evaluate=["metrics.csv","weeks.parquet","complete.json"]),
                      prerequisite=["gross_window_control_a001_history","hybrid_benchmark_a001_test"])
    else:run(sys.argv[1])
