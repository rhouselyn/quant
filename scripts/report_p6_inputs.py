"""Pair original and incrementally augmented P6 portfolios under the registered direction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_p6_inputs as run
from p6_input_data import ROOT, ARMS, sha, write


def report():
    from threadpoolctl import threadpool_limits
    from quant_mvp.financial_scoring import fuse_probability_epochs
    import replay_linear_seed_ensemble as linear
    import weekly_policy_study as study
    from run_cross_rank_expert import save
    import rank_risk_parent as parent

    out=run.OUT/"report";out.mkdir(exist_ok=True)
    linear.OUT=out
    fitted=[]
    for seed in run.SEEDS:
        path=run.LINEAR/f"seed{seed}/heads.pt"
        checkpoint=torch.load(path,weights_only=True,map_location="cpu")
        assert sha(path)==linear.read(path.with_name("validation_lock.json"))["heads_sha256"]
        heads={}
        for side,p in checkpoint.items():
            net=linear.tail.model_for("linear",33);net.load_state_dict(p["state"])
            heads[side]=(net.eval(),p["center"].numpy(),p["scale"].numpy())
        fitted.append(heads)
    row_count=0;all_tables=[]
    for phase in ("validation","test"):
        signal=study.calendar(phase)
        folder=run.STANDARD/("validation" if phase=="validation" else "history")
        frame,schedule,_=linear.tail.phase_proxy(folder,linear.tail.snapshot(folder),run.TAPE,
                                                run.TAPE.with_name("eligibility.parquet"),phase=phase)
        schedule=schedule[schedule.date.isin(signal.index)]
        frame=frame[frame.date.isin(signal.index)]
        np.testing.assert_array_equal(schedule.date,signal.index)
        weekly=[];events=[];diagnostic=[]
        for arm in ("BASE",*ARMS):
            loaded=[]
            for seed in run.SEEDS:
                spec=run.spec(arm,seed)
                lock=run.read(spec["lock"])
                scores=Path(spec["validation_scores"] if phase=="validation" else spec["test_scores"])
                metadata=run.read(scores.with_suffix(".json"))
                assert sha(scores)==metadata["scores_sha256"]
                if arm!="BASE":
                    assert run.read(run.OUT/f"history_{arm}.json")["complete"]
                rows=pd.read_parquet(scores)
                rows["date"]=pd.to_datetime(rows.date)
                sides=[fuse_probability_epochs(rows,lock[side+"_epochs"])[["date","symbol","score"]]
                       for side in ("long","short")]
                scored=linear.tail.score_pair(frame,*sides,schedule)
                for col in ("score_long","score_short"):
                    scored[col]=scored.groupby("date")[col].transform(linear.tail.zscore)
                loaded.append(linear.tail.attach_features(scored,folder/"weekly.parquet",linear.FEATURES))
            with threadpool_limits(limits=4):
                books=linear.ensemble_orders(loaded,fitted,phase,arm)
                direct=linear.ensemble_orders(loaded,[{} for _ in fitted],phase,arm+"_direct")
            if arm=="BASE":
                reference=ROOT/f"outputs/p6_muon_linear_seeds_v1/orders/{phase}/P6_MUON_SQRELU_linear"
                for name in ("L20","S10"):
                    old=pd.read_parquet(reference/(name+".parquet"))
                    old=old[old.date.isin(signal.index)].sort_values(["date","symbol"]).reset_index(drop=True)
                    new=books[name].sort_values(["date","symbol"]).reset_index(drop=True)
                    for c in ("score_long","score_short"):
                        np.testing.assert_allclose(new[c],old[c],atol=1.e-12,rtol=0,equal_nan=True)
            for kind,book in (("linear",books),("direct",direct)):
                for name,exposure in linear.tail.BOOKS.items():
                    for fee,borrow in ((10,.0835),(30,.12)):
                        w,_=linear.tail.run_book(book[name],schedule,exposure,fee,borrow)
                        diagnostic.append(w.assign(arm=arm,kind=kind,book=name,fee=fee))
            plans={}
            for day,v in signal.items():
                sign=1 if v>0 else -1
                plans[day]={} if pd.isna(v) else parent.pick_targets(
                    books["L20" if sign>0 else "S10"].query("date==@day"),20 if sign>0 else 0,
                    10 if sign<0 else 0,1. if sign>0 else 0.,1. if sign<0 else 0.)
            for fee,borrow in ((10,.0835),(30,.12)):
                # Order frames include identical execution and return fields for either side.
                w,e=parent.replay(books["L20"],signal.index,(20,10,0.,0.),fee,borrow,
                                  target_picker=lambda g,*_:plans[g.date.iloc[0]])
                w=w.merge(schedule,on="date",validate="one_to_one").assign(arm=arm,fee=fee)
                if arm=="BASE":
                    ref=pd.read_parquet(study.REFERENCE/f"{phase}_weeks.parquet").query("arm=='top_equal' and fee==@fee")
                    np.testing.assert_array_equal(w.date,ref.date)
                    for c in ("net","gross_ret","borrow_cost","trading_cost","turnover","long_w","short_w"):
                        np.testing.assert_allclose(w[c],ref[c],atol=1.e-12,rtol=0)
                weekly.append(w)
                if fee==10:events.append(e.assign(arm=arm))
            print(phase,arm,"complete",flush=True)
        weekly=pd.concat(weekly,ignore_index=True)
        save(out/f"{phase}_weeks.parquet",lambda p:weekly.to_parquet(p,index=False))
        save(out/f"{phase}_events.parquet",lambda p:pd.concat(events,ignore_index=True).to_parquet(p,index=False))
        save(out/f"{phase}_books.parquet",lambda p:pd.concat(diagnostic,ignore_index=True).to_parquet(p,index=False))
        row_count+=len(weekly)
        rows=[]
        periods=["all","through2019"] if phase=="validation" else ["all","through2025"]
        for (arm,fee),g in weekly.groupby(["arm","fee"]):
            previous=("BASE",*ARMS)[list(("BASE",*ARMS)).index(arm)-1] if arm!="BASE" else "BASE"
            for period in [*periods,*g.date.dt.year.unique()]:
                s=g if period=="all" else g[g.date.dt.year.le(2019 if period=="through2019" else 2025)] if isinstance(period,str) else g[g.date.dt.year.eq(period)]
                for control in dict.fromkeys(["BASE",previous]):
                    ref=weekly[weekly.arm.eq(control)&weekly.fee.eq(fee)].set_index("date")
                    delta=s.net.to_numpy()-ref.loc[s.date].net.to_numpy()
                    rows.append(dict(arm=arm,fee=fee,period=str(period),control=control,weeks=len(s),
                                     **parent.independently_calculated(s),**parent.paired(s.net.to_numpy(),ref.loc[s.date].net.to_numpy()),
                                     ex_best3_bps=np.sort(delta)[:-3].mean()*1.e4))
        table=pd.DataFrame(rows);all_tables.append(table.assign(phase=phase))
        save(out/f"{phase}_metrics.csv",lambda p:table.to_csv(p,index=False))
        if phase=="validation":
            t=table[table.control.eq("BASE")].set_index(["period","arm","fee"])
            eligible=[]
            for arm in ARMS:
                a,b=t.loc[("all",arm)],t.loc[("all","BASE")]
                good=(a.cagr.gt(b.cagr).all() and a.max_drawdown.lt(b.max_drawdown).all()
                      and t.loc[("through2019",arm)].mean_delta_bps.gt(0).all()
                      and t.loc[("2020",arm)].mean_delta_bps.gt(0).all())
                if good:eligible.append(arm)
            chosen=max(eligible,key=lambda a:(t.loc[("all",a)].cagr-t.loc[("all","BASE")].cagr).min()) if eligible else "BASE"
            write(out/"selection.json",dict(selected=chosen,eligible=eligible,metrics=sha(out/"validation_metrics.csv")))
    gates={}
    t=all_tables[-1].query("control=='BASE'").set_index(["period","arm","fee"])
    for arm in ARMS:
        a,b=t.loc[("all",arm)],t.loc[("all","BASE")]
        gates[arm]=bool(a.cagr.gt(b.cagr).all() and a.max_drawdown.lt(b.max_drawdown).all()
                        and t.loc[("through2025",arm)].cagr.gt(t.loc[("through2025","BASE")].cagr).all())
    files={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".parquet")}
    write(out/"complete.json",dict(status="complete",rows=row_count,files=files,
                                  frozen_downstream=True,historical_gates=gates,locks=sha(run.OUT/"all_validation_locks.json")))
    # Check both fee ledgers again from individual fills, independently of the replay routine.
    import shutil
    from audit_weekly_event_batch import audit
    shutil.copy2(run.OUT/"input_manifest.json",out/"manifest.json")
    write(out/"audit.json",audit(out))
