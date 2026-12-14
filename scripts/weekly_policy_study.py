"""Shared publication, paired replay, and selection for calendar-aligned policies."""
import importlib.metadata
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from run_cross_rank_expert import save, sha

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
REFERENCE = ROOT / "outputs/rank_risk_v1/a005"
HISTORY_SIGNAL = ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"
ORDERS = ROOT / "outputs/p6_muon_linear_seeds_v1/orders"
TAG = "P6_MUON_SQRELU_linear"


def publish(name, attempt, entry, protocol, dependencies, inputs, products, prerequisite="rank_risk_a005_history"):
    import durable_research_worker as worker
    assert re.fullmatch(r"a[0-9]{3}", attempt)
    out = ROOT / "outputs" / (name + "_v1") / attempt
    source, manifest, plan = out/"source", out/"manifest.json", out/"jobs.json"
    central = ROOT / "outputs/research_worker_v1"
    if not plan.exists():
        source.mkdir(parents=True, exist_ok=False)
        for path in [entry, protocol, Path(__file__), *dependencies]:
            shutil.copy2(path, source)
        paths = [*source.iterdir(), *inputs, HISTORY_SIGNAL, REFERENCE/"complete.json",
                 REFERENCE/"validation_calendar.csv", REFERENCE/"validation_weeks.parquet", REFERENCE/"test_weeks.parquet"]
        for phase in ("validation","test"):
            paths += [ORDERS/phase/TAG/file for file in ("L20.parquet","S10.parquet","ranks.parquet")]
        hashes = {str(p):sha(p) for p in paths}
        ref = worker.read(REFERENCE/"complete.json")["files"]
        for file in ("validation_calendar.csv","validation_weeks.parquet","test_weeks.parquet"):
            assert hashes[str(REFERENCE/file)] == ref[file]
        worker.write(manifest,dict(attempt=attempt, files=hashes, python=sys.version, versions={
            k:importlib.metadata.version(k) for k in ("numpy","torch","pandas","scikit-learn","pyarrow")}))
        jobs = []
        for stage, files in products.items():
            jobs.append(dict(id=f"{name}_{attempt}_{stage}",attempt=f"{name}-{attempt}",
                        resource="cpu",cwd=str(source),hash_manifest=str(manifest),priority=66,resume_safe=True,
                        commands=[[sys.executable,"-B","-u",str(source/entry.name),stage]],
                        outputs=[str(out/f) for f in files],needs_states=[jobs[-1]["id"]] if jobs else
                        ([prerequisite] if isinstance(prerequisite,str) else list(prerequisite)),
                        env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")))
        worker.validate_jobs(worker.original.scan_jobs(central)+jobs)
        worker.write(plan,jobs)
    for job in worker.read(plan):
        worker.publish_job(central,job)
    print(plan,flush=True)


def calendar(phase):
    if phase=="validation":
        return pd.read_csv(REFERENCE/"validation_calendar.csv",parse_dates=["date"]).set_index("date").logit
    s=pd.read_csv(HISTORY_SIGNAL,parse_dates=["date"]).set_index("date").fixed_5
    assert len(s)==295 and s.notna().all()
    return s


def phase_inputs(phase, signal):
    import rank_risk_parent as parent
    directory=ORDERS/phase/TAG
    frame=pd.read_parquet(directory/"L20.parquet")
    frame=frame[frame.date.isin(signal.index)]
    schedule=frame[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(schedule.date,signal.index)
    np.testing.assert_array_equal(schedule.exit_at.iloc[:-1],schedule.entry_at.iloc[1:])
    ranks=pd.read_parquet(directory/"ranks.parquet",filters=[("long_n","=",0)])
    names={(d,s):g.sort_values(["mean_rank","symbol"]).symbol.tolist() for (d,s),g in ranks.groupby(["date","side"])}
    for side,name,spec in (("long","L20",(20,0,1.,0.)),("short","S10",(0,10,0.,1.))):
        book=pd.read_parquet(directory/(name+".parquet"))
        for day,g in book[book.date.isin(signal.index)].groupby("date"):
            assert names.get((day,side),[])[:max(spec[:2])]==[s for _,s in parent.pick_targets(g,*spec)]
    return frame,schedule,names


def ledger(out, phase, arm, frame, schedule, orders):
    import rank_risk_parent as parent
    result=[]
    def picker(g,*_):
        return orders[g.date.iloc[0]]
    for fee,borrow in ((10,.0835),(30,.12)):
        w,e=parent.replay(frame,schedule.date,(20,10,0.,0.),fee,borrow,target_picker=picker)
        if arm=="BASE":
            ref=pd.read_parquet(REFERENCE/f"{phase}_weeks.parquet").query("arm=='top_equal' and fee==@fee")
            np.testing.assert_array_equal(w.date,ref.date)
            for k in ("net","turnover","trading_cost","gross_ret","long_w","short_w","borrow_cost"):
                np.testing.assert_allclose(w[k],ref[k],rtol=0,atol=1e-12)
        result.append(w.merge(schedule,on="date",validate="one_to_one").assign(arm=arm,fee=fee))
        if fee==10:
            events=e.assign(arm=arm)
    print(phase,arm,flush=True)
    return pd.concat(result,ignore_index=True),events


def phase_arms(out,phase,candidates):
    if phase=="validation":
        return candidates
    lock=json.loads((out/"selection.json").read_text())
    assert sha(out/"validation_metrics.csv")==lock["metrics"] and sha(out/"fit.json")==lock["fit"]
    return list(dict.fromkeys(["BASE",lock["selected"]]))


def finish(out,phase,arms,pairs,extra_validation_gate=None,extra_history_gate=None):
    import rank_risk_parent as parent
    weekly=pd.concat([w for w,_ in pairs],ignore_index=True)
    save(out/f"{phase}_weeks.parquet",lambda p:weekly.to_parquet(p,index=False))
    save(out/f"{phase}_events.parquet",lambda p:pd.concat([e for _,e in pairs]).to_parquet(p,index=False))
    rows=[]
    for (arm,fee),g in weekly.groupby(["arm","fee"]):
        ref=weekly[weekly.arm.eq("BASE")&weekly.fee.eq(fee)].set_index("date")
        periods=[("all",g),("through2025",g[g.date.dt.year<=2025]),*g.groupby(g.date.dt.year)]
        if phase=="validation":
            periods.append(("through2019",g[g.date.dt.year<=2019]))
        for period,s in periods:
            a=s.net.to_numpy();b=ref.loc[s.date].net.to_numpy()
            result=parent.independently_calculated(s)
            rows.append(dict(arm=arm,fee=fee,period=str(period),weeks=len(s),**result,**parent.paired(a,b),
                             ex_best3_bps=np.sort(a-b)[:-3].mean()*1e4))
    t=pd.DataFrame(rows);path=out/f"{phase}_metrics.csv"
    save(path,lambda p:t.to_csv(p,index=False))
    def gates(arm,period):
        table=t[t.period.eq(period)].set_index(["arm","fee"])
        candidate,base=table.loc[arm],table.loc["BASE"]
        return (candidate.cagr-base.cagr).min(),(base.max_drawdown-candidate.max_drawdown).min()
    if phase=="validation":
        eligible=[a for a in arms[1:] if min(gates(a,"all"))>0 and t.loc[t.arm.eq(a)&t.period.isin(["through2019","2020"]),"mean_delta_bps"].min()>0
                  and (extra_validation_gate is None or extra_validation_gate(t,a))]
        chosen=max(eligible,key=lambda a:gates(a,"all")[0]) if eligible else "BASE"
        result=dict(selected=chosen,eligible=eligible,metrics=sha(path),fit=sha(out/"fit.json"))
        target=out/"selection.json"
    else:
        chosen=json.loads((out/"selection.json").read_text())["selected"]
        result=dict(selected=chosen,historical_gate=bool(chosen!="BASE" and min(gates(chosen,"all"))>0 and gates(chosen,"through2025")[0]>0
                    and (extra_history_gate is None or extra_history_gate(t,chosen))),
                    files={v.name:sha(v) for v in out.iterdir() if v.suffix in (".csv",".parquet") or v.name in ("fit.json","selection.json")})
        target=out/"complete.json"
    save(target,lambda p:p.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8"))
