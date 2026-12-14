"""OOF market-state models and same-side partial portfolio rebalancing."""
import json
import os
import re
import shutil
import sys
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

ROOT=Path(os.environ.get("QUANT_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
OUT=Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/dataset_v2"
BASE=ROOT/"outputs/rank_risk_v1/a005"
P6=ROOT/"outputs/p6_muon_linear_seeds_v1"
ARM="P6_MUON_SQRELU_linear"
FIELDS="ret1 ret5 ret20 vol20 close_pos d_on d_in amount_z20".split()
ARMS=("BASE","V50","V75","CASH","NEUTRAL","V50_CASH","ADAPT")
torch.set_num_threads(1)


def state_features(directory, dates):
    f=pd.read_parquet(directory/"weekly.parquet",columns=["date","observed",*FIELDS])
    f=f[f.observed & f.date.isin(dates)].replace([np.inf,-np.inf],np.nan)
    g=f.groupby("date")
    quantiles=g[FIELDS].quantile([.1,.5,.9]).unstack()
    quantiles.columns=[f"{k}_{p}" for k,p in quantiles.columns]
    for k in ("ret1","ret5"):
        quantiles[k+"_positive"]=f[k].gt(0).where(f[k].notna()).groupby(f.date).mean()
    market=pd.read_csv(directory/"market_features.csv",parse_dates=["date"]).set_index("date")
    result=quantiles.join(market,validate="one_to_one").reindex(dates)
    assert result.shape==(len(dates),32) and result.notna().any(axis=1).all()
    return result.astype(float)


def oof_labels():
    columns=["date","symbol","decision_at","fold_cutoff","label_available_at","long_r","short_r","short_ok","amount","encoder_score"]
    ranks=[]
    for seed in range(42,47):
        f=pd.read_parquet(P6/f"P6_MUON_SQRELU/seed{seed}/oof_source.parquet",columns=columns).set_index(["date","symbol"]).sort_index()
        assert f.index.is_unique and f.decision_at.ge(f.fold_cutoff).all()
        if not ranks: sample=f.drop(columns="encoder_score")
        else: pd.testing.assert_frame_equal(sample,f.drop(columns="encoder_score"))
        r=f.encoder_score.groupby(level=0).rank(pct=True)
        if ranks:np.testing.assert_array_equal(r.notna(),ranks[0].notna())
        ranks.append(r)
    source=sample.assign(score=sum(ranks)/len(ranks)).reset_index()
    result=[]
    for day,g in source.groupby("date"):
        if g.label_available_at.max()>=pd.Timestamp("2018-01-01",tz="Asia/Shanghai"):continue
        g=g[np.isfinite(g.score)]
        l=g.sort_values(["score","symbol"],ascending=[False,True]).head(20)
        liquid=g[np.isfinite(g.amount) & g.amount.gt(0)]
        s=liquid.loc[liquid.amount.rank(pct=True).gt(.6)&liquid.short_ok].sort_values(["score","symbol"]).head(10)
        assert len(l)==20 and len(s)==10
        result.append(dict(date=day,long=l.long_r.fillna(0).mean(),short=-s.short_r.fillna(0).mean()-.0835*7/365))
    y=pd.DataFrame(result).set_index("date")
    assert len(y)==408 and np.isfinite(y).all().all()
    return y


def model():
    return nn.Sequential(nn.Linear(32,16),nn.GELU(),nn.Linear(16,2))


def train_net(x,y,path,steps,factory=model):
    from run_cross_rank_expert import save
    torch.manual_seed(42)
    net=factory();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    history=[]
    if path.exists():
        cp=torch.load(path,weights_only=True);net.load_state_dict(cp["state"]);opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"]);history=cp["history"]
    for step in range(len(history)+1,steps+1):
        loss=nn.functional.huber_loss(net(x),y,delta=2.)
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
        history.append(float(loss.detach()))
        if step%10==0 or step==steps:
            cp=dict(state=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),history=history)
            save(path,lambda p:torch.save(cp,p))
    return net


def transform(frame,med,scale):
    x=frame.to_numpy(float)
    return np.clip((np.where(np.isfinite(x),x,med)-med)/scale,-6,6).astype("float32")


def train():
    from run_cross_rank_expert import dump,save,sha
    y=oof_labels()
    frame=state_features(DATA/"snapshots/BQ_F0_r2",y.index)
    lo,med,hi=np.nanpercentile(frame,[25,50,75],axis=0);scale=np.maximum(hi-lo,1e-6)
    assert np.isfinite(med).all()
    x=transform(frame,med,scale)
    target=y.to_numpy("float32")*100
    ridge=Ridge(alpha=100).fit(x,target)
    nnfit=train_net(torch.from_numpy(x),torch.from_numpy(target),OUT/"net.pt",120)
    with torch.no_grad(): pred=(ridge.predict(x)+nnfit(torch.from_numpy(x)).numpy())/2
    threshold=float(np.quantile(abs(pred[:,0]-pred[:,1]),.75))
    save(OUT/"oof_training.parquet",lambda p:frame.join(y).reset_index().to_parquet(p,index=False))
    dump("fit.json",dict(coef=ridge.coef_.tolist(),intercept=ridge.intercept_.tolist(),med=med.tolist(),scale=scale.tolist(),
         features=list(frame.columns),weeks=len(y),first=str(y.index.min()),last=str(y.index.max()),threshold=threshold,
         net_sha=sha(OUT/"net.pt"),training_sha=sha(OUT/"oof_training.parquet")))


def blend(target,previous,allowed,carry,size):
    old={k:w for k,w in previous.items() if k in allowed and w>0}
    total=sum(old.values())
    if total==0:carry=0.
    result={k:w*size*(1-carry) for k,w in target.items()}
    if carry:
        for k,w in old.items():result[k]=result.get(k,0.)+size*carry*w/total
    assert abs(sum(result.values())-sum(target.values())*size)<1e-10
    return result


def preflight():
    from run_cross_rank_expert import dump
    prior={(1,"a"):.5,(1,"b"):.5}
    assert blend({(1,"c"):1.},prior,{(1,"b")},.5,1.)=={(1,"c"):.5,(1,"b"):.5}
    assert blend({(-1,"a"):1.},prior,{(-1,"a")},.75,.5)=={(-1,"a"):.5}
    torch.manual_seed(2)
    x=torch.randn(21,32);y=torch.randn(21,2)
    a=train_net(x,y,OUT/"smoke_full.pt",21)
    path=OUT/"smoke_resume.pt";train_net(x,y,path,10);b=train_net(x,y,path,21)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    dump("ready.json",dict(resume=True,eligibility=True,nominal_budget=True))


def evaluate(phase):
    import rank_risk_parent as parent
    from run_cross_rank_expert import dump,save,sha
    fit=json.loads((OUT/"fit.json").read_text());assert sha(OUT/"net.pt")==fit["net_sha"]
    if phase=="validation":
        signal=pd.read_csv(BASE/"validation_calendar.csv",parse_dates=["date"]).set_index("date").logit
        arms=ARMS
    else:
        lock=json.loads((OUT/"selection.json").read_text())
        assert sha(OUT/"fit.json")==lock["fit"] and sha(OUT/"validation_metrics.csv")==lock["metrics"]
        signal=pd.read_csv(ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",parse_dates=["date"]).set_index("date").fixed_5
        arms=list(dict.fromkeys(["BASE",lock["selected"]]))
    folder=P6/"orders"/phase/ARM
    f=pd.read_parquet(folder/"L20.parquet");f=f[f.date.isin(signal.index)]
    dates=f[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(dates.date,signal.index);np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    ranks=pd.read_parquet(folder/"ranks.parquet",filters=[("long_n","=",0)])
    allowed={(d,s):{(1 if s=="long" else -1,n) for n in g.symbol} for (d,s),g in ranks.groupby(["date","side"])}
    specs={"long":("L20",(20,0,1.,0.)),"short":("S10",(0,10,0.,1.)),"neutral":("LS50",(20,10,.5,.5))}
    books={}
    for side,(name,spec) in specs.items():
        book=pd.read_parquet(folder/(name+".parquet"))
        books[side]={d:parent.pick_targets(g,*spec) for d,g in book[book.date.isin(signal.index)].groupby("date")}
    market=state_features(DATA/"standard_v1/snapshots"/("validation" if phase=="validation" else "history"),signal.index)
    assert list(market.columns)==fit["features"]
    x=transform(market,np.array(fit["med"]),np.array(fit["scale"]))
    nnfit=model();nnfit.load_state_dict(torch.load(OUT/"net.pt",weights_only=True)["state"])
    with torch.no_grad(): p=nnfit(torch.from_numpy(x)).numpy()
    q=x@np.array(fit["coef"],dtype="float32").T+np.array(fit["intercept"],dtype="float32")
    nn_gap=p[:,0]-p[:,1];ridge_gap=q[:,0]-q[:,1];average=(nn_gap+ridge_gap)/2
    both=((nn_gap>0)==signal.gt(0))&((ridge_gap>0)==signal.gt(0))
    conflict=(abs(average)>=fit["threshold"])&((average>0)!=signal.gt(0))&signal.notna()
    save(OUT/f"{phase}_signals.csv",lambda path:pd.DataFrame(dict(bce=signal,ridge=ridge_gap,net=nn_gap,conflict=conflict,both=both)).to_csv(path))
    weeks=[];events=[]
    for arm in arms:
        orders={};previous={}
        for day,g in f.groupby("date"):
            if pd.isna(signal.loc[day]):
                orders[day]={};previous={};continue
            side="long" if signal.loc[day]>0 else "short"
            if arm=="NEUTRAL" and conflict.loc[day]: target=books["neutral"][day]
            else:
                carry={"V50":.5,"V75":.75,"V50_CASH":.5,"ADAPT":0. if both.loc[day] else .75}.get(arm,0.)
                size=.5 if arm in ("CASH","V50_CASH") and conflict.loc[day] else 1.
                target=blend(books[side][day],previous,allowed[day,side],carry,size)
            orders[day]=target
            entry=g.set_index("symbol")
            previous={k:w for k,w in target.items() if entry.at[k[1],"long_entry" if k[0]>0 else "short_entry"]}
        def picker(g,*_):return orders[g.date.iloc[0]]
        for fee,borrow in ((10,.0835),(30,.12)):
            w,e=parent.replay(f,dates.date,(20,10,0.,0.),fee,borrow,target_picker=picker)
            if arm=="BASE":
                ref=pd.read_parquet(BASE/f"{phase}_weeks.parquet").query("arm=='top_equal' and fee==@fee")
                np.testing.assert_array_equal(w.date,ref.date)
                for k in ("turnover","net","gross_ret","long_w","short_w","trading_cost","borrow_cost"):np.testing.assert_allclose(w[k],ref[k],atol=1e-12,rtol=0)
            weeks.append(w.merge(dates,on="date",validate="one_to_one").assign(arm=arm,fee=fee))
            if fee==10: events.append(e.assign(arm=arm))
        print(phase,arm,flush=True)
    weekly=pd.concat(weeks,ignore_index=True)
    save(OUT/f"{phase}_weeks.parquet",lambda p:weekly.to_parquet(p,index=False))
    save(OUT/f"{phase}_events.parquet",lambda p:pd.concat(events).to_parquet(p,index=False))
    rows=[]
    for (arm,fee),group in weekly.groupby(["arm","fee"]):
        ref=weekly[weekly.arm.eq("BASE")&weekly.fee.eq(fee)].set_index("date")
        for period,g in [("all",group),("through2025",group[group.date.dt.year<=2025]),*group.groupby(group.date.dt.year)]:
            a=g.net.to_numpy();b=ref.loc[g.date].net.to_numpy()
            rows.append(dict(arm=arm,fee=fee,period=str(period),weeks=len(g),**parent.independently_calculated(g),**parent.paired(a,b),
                        ex_best3_bps=np.sort(a-b)[:-3].mean()*1e4))
    t=pd.DataFrame(rows);path=OUT/f"{phase}_metrics.csv";save(path,lambda p:t.to_csv(p,index=False))
    def gates(k,period):
        v=t[t.period==period].set_index(["arm","fee"]);a,b=v.loc[k],v.loc["BASE"]
        return (a.cagr-b.cagr).min(),(b.max_drawdown-a.max_drawdown).min()
    if phase=="validation":
        pool=[a for a in arms[1:] if min(gates(a,"all"))>0 and (t.loc[t.arm.eq(a)&t.fee.eq(10)&t.period.isin(["2018","2019","2020"]),"mean_delta_bps"]>0).sum()>=2]
        selected=max(pool,key=lambda a:gates(a,"all")[0]) if pool else "BASE"
        dump("selection.json",dict(selected=selected,eligible=pool,metrics=sha(path),fit=sha(OUT/"fit.json")))
    else:
        k=lock["selected"]
        dump("complete.json",dict(selected=k,historical_gate=bool(k!="BASE" and min(gates(k,"all"))>0 and gates(k,"through2025")[0]>0),
             hashes={v.name:sha(v) for v in OUT.iterdir() if v.suffix in (".csv",".parquet") or v.name in ("fit.json","selection.json")}))


def publish(attempt):
    import durable_research_worker as worker
    from run_cross_rank_expert import sha
    assert re.fullmatch("a[0-9]{3}",attempt)
    out=ROOT/"outputs/exposure_vintage_v1"/attempt;source=out/"source";manifest=out/"manifest.json";jobfile=out/"jobs.json"
    central=ROOT/"outputs/research_worker_v1"
    if not jobfile.exists():
        source.mkdir(parents=True,exist_ok=False)
        prior=ROOT/"outputs/cross_rank_expert_v1/a001"
        for p in [Path(__file__),prior/"source/run_cross_rank_expert.py",prior/"source/rank_risk_parent.py",ROOT/"docs/research_20261202_exposure_vintage_protocol.md"]:
            shutil.copy2(p,source)
        paths=[*source.iterdir(),BASE/"complete.json",BASE/"validation_calendar.csv",BASE/"validation_weeks.parquet",BASE/"test_weeks.parquet",
               ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",P6/"oof_manifest.json"]
        for seed in range(42,47):paths.append(P6/f"P6_MUON_SQRELU/seed{seed}/oof_source.parquet")
        for directory in (DATA/"snapshots/BQ_F0_r2",DATA/"standard_v1/snapshots/validation",DATA/"standard_v1/snapshots/history"):
            paths.extend(directory/k for k in ("market_features.csv","weekly.parquet","manifest.json"))
        for phase in ("validation","test"):paths.extend(P6/"orders"/phase/ARM/k for k in ("L20.parquet","S10.parquet","LS50.parquet","ranks.parquet"))
        hashes={str(p):sha(p) for p in paths}
        for registered in (worker.read(prior/"manifest.json")["files"],worker.read(P6/"oof_manifest.json")):
            for k,h in hashes.items():
                if k in registered:assert h==registered[k],k
        for k in ("rank_risk_parent.py","run_cross_rank_expert.py"):
            assert hashes[str(source/k)]==worker.read(prior/"manifest.json")["files"][str(prior/"source"/k)]
        worker.write(manifest,dict(attempt=attempt,files=hashes,python=sys.version,versions={k:importlib.metadata.version(k) for k in ("numpy","pandas","torch","scikit-learn","pyarrow")}))
        jobs=[]
        for stage,products in (("preflight",["ready.json"]),("train",["fit.json","net.pt","oof_training.parquet"]),("validation",["selection.json","validation_metrics.csv"]),("history",["complete.json","test_metrics.csv"])):
            jobs.append(dict(id=f"exposure_vintage_{attempt}_{stage}",attempt="exposure-vintage-"+attempt,priority=65,cwd=str(source),hash_manifest=str(manifest),
                        needs_states=[jobs[-1]["id"]] if jobs else ["rank_risk_a005_history"],resume_safe=True,resource="cpu",
                        commands=[[sys.executable,"-B","-u",str(source/Path(__file__).name),stage]],outputs=[str(out/p) for p in products],
                        env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")))
        worker.validate_jobs(worker.original.scan_jobs(central)+jobs);worker.write(jobfile,jobs)
    for job in worker.read(jobfile):worker.publish_job(central,job)
    print(jobfile)


if __name__=="__main__":
    stage=sys.argv[1]
    torch.use_deterministic_algorithms(True)
    if stage=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[stage]()
