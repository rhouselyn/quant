"""Cross-sectional rank regression and conditional portfolio breadth."""
import hashlib
import importlib.metadata
import json
import os
import pickle
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from torch import nn

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
OUT = Path(__file__).resolve().parent.parent
PARENT = ROOT / "outputs/rank_risk_v1/a005"
DATA = ROOT / "outputs/dataset_v2"
ORDER = ROOT / "outputs/p6_muon_linear_seeds_v1/orders"
TAG = "P6_MUON_SQRELU_linear"
FEATURES = "ret1 ret2 ret5 ret10 ret20 ret60 oc hl close_pos vol5 vol20 vol60 mom5 mom20 mom60 vlog vchg volume_z5 volume_z20 volume_z60 range5 range20 range60 amount_z20 d_on d_in dfront d_onn d_back d_mon".split()
ARMS = ("BASE","WIDE","HALF","CONDITIONAL","FUSED","EXPERT_HALF")
KEY = ["date","symbol"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path, writer):
    tmp=path.with_suffix(path.suffix+".tmp")
    writer(tmp)
    tmp.replace(path)


def dump(name, value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def features(directory, days=None):
    raw=pd.read_parquet(directory/"weekly.parquet",columns=KEY+FEATURES+["observed"])
    if days is not None:
        raw=raw.loc[raw.date.isin(days)]
    raw=raw.loc[raw.observed].set_index(KEY).sort_index()
    assert raw.index.is_unique
    return (2*raw[FEATURES].replace([np.inf,-np.inf],np.nan).groupby(level="date").rank(pct=True)-1).fillna(0).astype("float32")


def fit_tree(x,y,w,path,steps,interval=30,min_leaf=150):
    if path.exists():
        with path.open("rb") as f:
            tree=pickle.load(f)
    else:
        tree=HistGradientBoostingRegressor(max_iter=interval,learning_rate=.06,max_leaf_nodes=15,
                min_samples_leaf=min_leaf,l2_regularization=5,early_stopping=False,warm_start=True,random_state=42)
    for end in range(getattr(tree,"n_iter_",0)+interval,steps+1,interval):
        tree.set_params(max_iter=end).fit(x,y,sample_weight=w)
        save(path,lambda p:p.write_bytes(pickle.dumps(tree,protocol=5)))
        print("tree iteration",end,flush=True)
    return tree


def net():
    return nn.Sequential(nn.Linear(len(FEATURES),64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))


def fit_net(x,y,w,path,steps,batch=2048):
    torch.manual_seed(42)
    m=net()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    history=[]
    if path.exists():
        cp=torch.load(path,weights_only=True)
        m.load_state_dict(cp["model"]);opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        history=cp["history"]
    for ep in range(len(history),steps):
        total=0.
        for ix in torch.randperm(len(x)).split(batch):
            error=m(x[ix]).flatten()-y[ix]
            loss=(w[ix]*error.square()).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(ix)
        history.append(total/len(x))
        cp=dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),history=history)
        save(path,lambda p:torch.save(cp,p))
        print("net epoch",ep+1,history[-1],flush=True)
    return m


def order_names(rows,side):
    rows=rows.sort_values(["mean_rank","symbol"]).copy()
    n=len(rows)
    if not n:
        return [], [], [], False
    ascending=side=="short"
    expert=rows[["tree","net"]].rank(ascending=ascending,method="average")
    base=np.arange(n)/(max(1,n-1))
    rows["expert"]=((expert-1)/max(1,n-1)).mean(axis=1)
    rows["fused"]=(base+rows.expert.to_numpy())*.5
    size=20 if side=="long" else 10
    confident=(expert.iloc[:size] <= n/4).all(axis=1).sum() >= size/2
    return (rows.symbol.tolist(),rows.sort_values(["fused","symbol"]).symbol.tolist(),
            rows.sort_values(["expert","symbol"]).symbol.tolist(),bool(confident))


def allocation(names,side,mode):
    base,fused,expert,confident=names
    n,sign=(20,1) if side=="long" else (10,-1)
    if mode=="WIDE" or (mode=="CONDITIONAL" and not confident):
        n*=2
    first=fused if mode=="FUSED" else base
    second={"HALF":fused,"EXPERT_HALF":expert}.get(mode,first)
    assert len(first)>=n and len(second)>=n
    target={}
    for basket in (first[:n],second[:n]):
        for s in basket:
            target[sign,s]=target.get((sign,s),0.)+.5/n
    assert abs(sum(target.values())-1)<1e-12
    return target


def preflight():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(200,30)).astype("float32");y=rng.normal(size=200).astype("float32");w=np.ones(200,dtype="float32")
    for f in ("full","restored"):
        path=OUT/f"smoke_tree_{f}.pkl"
        if f=="restored":
            fit_tree(x,y,w,path,3,3,5)
        m=fit_tree(x,y,w,path,6,3,5)
        if f=="full": ref=m.predict(x)
        else: np.testing.assert_array_equal(m.predict(x),ref)
        path=OUT/f"smoke_net_{f}.pt";args=[torch.from_numpy(a) for a in (x,y,w)]
        if f=="restored":fit_net(*args,path,2,64)
        n=fit_net(*args,path,4,64)
        if f=="full": refnet=n.state_dict()
        else: assert all(torch.equal(v,refnet[k]) for k,v in n.state_dict().items())
    rows=pd.DataFrame(dict(symbol=[f"s{i:03d}" for i in range(60)],mean_rank=np.arange(60),tree=np.arange(60),net=np.arange(60)))
    for side,first in (("long","s059"),("short","s000")):
        ranked=order_names(rows,side);assert ranked[2][0]==first
        for mode in ARMS:allocation(ranked,side,mode)
    dump("ready.json",dict(resume_equivalent=True,policy_checks=12))


def train():
    directory=DATA/"snapshots/BQ_F0_r2"
    label=pd.read_parquet(directory/"labels.parquet")
    cutoff=pd.Timestamp("2018-01-01",tz="Asia/Shanghai")
    good=label.valid & label.decision_at.lt(label.entry_at) & label.entry_at.lt(label.exit_at) & label.label_available_at.ge(label.exit_at) & label.label_available_at.lt(cutoff) & np.isfinite(label.ret)
    known=label.loc[good].set_index(KEY)
    panel=features(directory,known.index.get_level_values("date").unique()).join(known[["ret","label_available_at"]],how="inner",validate="one_to_one")
    grp=panel.groupby(level="date").ret
    y=(2*grp.rank(pct=True)-1).to_numpy("float32")
    w=(1/grp.transform("size")).to_numpy(float)
    w=(w/w.mean()).astype("float32")
    x=panel[FEATURES].to_numpy("float32")
    tree=fit_tree(x,y,w,OUT/"tree.pkl",150)
    fit_net(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(w),OUT/"net.pt",8)
    dump("fit.json",dict(rows=len(x),weeks=grp.ngroups,last_label=str(panel.label_available_at.max()),trees=tree.n_iter_,
                         files={p:sha(OUT/p) for p in ("tree.pkl","net.pt")}))


def evaluate(phase):
    import rank_risk_parent as parent
    if phase=="validation":
        sig=pd.read_csv(PARENT/"validation_calendar.csv",parse_dates=["date"]).set_index("date").logit
        arms=ARMS
    else:
        lock=json.loads((OUT/"selection.json").read_text())
        assert sha(OUT/"validation_metrics.csv")==lock["hash"] and sha(OUT/"fit.json")==lock["fit"]
        sig=pd.read_csv(ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv",parse_dates=["date"]).set_index("date").fixed_5
        arms=list(dict.fromkeys(["BASE",lock["selected"]]))
    folder=ORDER/phase/TAG
    frame=pd.read_parquet(folder/"L20.parquet")
    frame=frame[frame.date.isin(sig.index)]
    dates=frame[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    np.testing.assert_array_equal(dates.date,sig.index)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    ranks=pd.read_parquet(folder/"ranks.parquet",filters=[("long_n","=",0)])
    ranks=ranks[ranks.date.isin(sig.index)].copy()
    if len(arms)>1:
        fit=json.loads((OUT/"fit.json").read_text())
        for p,h in fit["files"].items(): assert sha(OUT/p)==h
        with (OUT/"tree.pkl").open("rb") as f: tree=pickle.load(f)
        mlp=net().eval();mlp.load_state_dict(torch.load(OUT/"net.pt",weights_only=True)["model"])
        x=features(DATA/"standard_v1/snapshots"/("validation" if phase=="validation" else "history"),sig.index)
        xarr=x.to_numpy()
        with torch.inference_mode():
            scores=pd.DataFrame(dict(tree=tree.predict(xarr),net=mlp(torch.from_numpy(xarr)).flatten().numpy()),index=x.index)
        ranks=ranks.merge(scores.reset_index(),on=KEY,how="left",validate="many_to_one")
        ranks[["tree","net"]]=ranks[["tree","net"]].fillna(0)
    else:
        ranks["tree"]=ranks["net"]=0.
    ranking={(d,s):order_names(g,s) for (d,s),g in ranks.groupby(["date","side"])}
    # Exact BASE check against both parent books for every week, including empty short pools.
    for s,b,spec in (("long","L20",(20,0,1.,0.)),("short","S10",(0,10,0.,1.))):
        old=pd.read_parquet(folder/(b+".parquet"))
        for d,g in old[old.date.isin(sig.index)].groupby("date"):
            names=ranking.get((d,s),([],))[0][:max(spec[:2])]
            assert names==[symbol for _,symbol in parent.pick_targets(g,*spec)]
    weeks=[];events=[]
    for arm in arms:
        orders={}
        for d,v in sig.items():
            if pd.isna(v):orders[d]={}
            else:
                side="long" if v>0 else "short"
                orders[d]=allocation(ranking[d,side],side,arm)
        def picker(g,*_):return orders[g.date.iloc[0]]
        for fee,borrow in ((10,.0835),(30,.12)):
            w,e=parent.replay(frame,dates.date,(20,10,0.,0.),fee,borrow,target_picker=picker)
            if arm=="BASE":
                ref=pd.read_parquet(PARENT/f"{phase}_weeks.parquet").query("arm=='top_equal' and fee==@fee")
                np.testing.assert_array_equal(w.date,ref.date)
                for col in ("net","gross_ret","turnover","borrow_cost","trading_cost","long_w","short_w"):
                    np.testing.assert_allclose(w[col],ref[col],rtol=0,atol=1e-12)
            weeks.append(w.merge(dates,on="date",validate="one_to_one").assign(arm=arm,fee=fee))
            if fee==10:events.append(e.assign(arm=arm))
        print(phase,arm,flush=True)
    weekly=pd.concat(weeks,ignore_index=True)
    save(OUT/f"{phase}_weeks.parquet",lambda p:weekly.to_parquet(p,index=False))
    save(OUT/f"{phase}_events.parquet",lambda p:pd.concat(events).to_parquet(p,index=False))
    metrics=[]
    for (arm,fee),g in weekly.groupby(["arm","fee"]):
        ref=weekly.loc[weekly.arm.eq("BASE")&weekly.fee.eq(fee)].set_index("date")
        for period,s in [("all",g),("through2025",g[g.date.dt.year<=2025]),*g.groupby(g.date.dt.year)]:
            a=s.net.to_numpy();b=ref.loc[s.date].net.to_numpy()
            metrics.append(dict(arm=arm,fee=fee,period=str(period),weeks=len(s),**parent.independently_calculated(s),
                       **parent.paired(a,b),ex_best3_bps=np.sort(a-b)[:-3].mean()*1e4))
    table=pd.DataFrame(metrics)
    file=OUT/f"{phase}_metrics.csv"
    save(file,lambda p:table.to_csv(p,index=False))
    def delta(key,period):
        v=table[table.period==period].set_index(["arm","fee"]);a,b=v.loc[key],v.loc["BASE"]
        return (a.cagr-b.cagr).min(),(b.max_drawdown-a.max_drawdown).min()
    if phase=="validation":
        eligible=[a for a in arms[1:] if min(delta(a,"all"))>0 and (table.loc[table.arm.eq(a)&table.fee.eq(10)&table.period.isin(["2018","2019","2020"]),"mean_delta_bps"]>0).sum()>=2]
        selected=max(eligible,key=lambda a:delta(a,"all")[0]) if eligible else "BASE"
        dump("selection.json",dict(selected=selected,eligible=eligible,hash=sha(file),fit=sha(OUT/"fit.json")))
    else:
        k=lock["selected"]
        dump("complete.json",dict(selected=k,historical_gate=bool(k!="BASE" and min(delta(k,"all"))>0 and delta(k,"through2025")[0]>0),
             files={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.suffix in (".parquet",".csv") or p.name in ("selection.json","fit.json")}))


def publish(attempt):
    import durable_research_worker as worker
    assert re.fullmatch("a[0-9]{3}",attempt)
    out=ROOT/"outputs/cross_rank_expert_v1"/attempt
    src=out/"source";manifest=out/"manifest.json";jobfile=out/"jobs.json"
    central=ROOT/"outputs/research_worker_v1"
    if not jobfile.exists():
        src.mkdir(parents=True,exist_ok=False)
        for p in (Path(__file__),PARENT/"source/rank_risk_parent.py",ROOT/"docs/research_20261202_cross_rank_expert_protocol.md"):
            shutil.copy2(p,src)
        paths=[*src.iterdir(),PARENT/"complete.json",PARENT/"validation_calendar.csv",PARENT/"test_weeks.parquet",
               PARENT/"validation_weeks.parquet",ROOT/"outputs/bce_final_audit_v1/complete_calendar_signals.csv"]
        for name in ("manifest.json","labels.parquet","weekly.parquet"):
            paths.append(DATA/"snapshots/BQ_F0_r2"/name)
        for phase,folder in (("validation","validation"),("test","history")):
            paths += [DATA/"standard_v1/snapshots"/folder/name for name in ("manifest.json","weekly.parquet")]
            paths += [ORDER/phase/TAG/name for name in ("ranks.parquet","S10.parquet","L20.parquet")]
        hashes={str(p):sha(p) for p in paths}
        parent_manifest=worker.read(PARENT/"manifest.json")["files"]
        for p,h in hashes.items():
            if p in parent_manifest:assert parent_manifest[p]==h,p
        for name in ("test_weeks.parquet","validation_weeks.parquet","validation_calendar.csv"):
            assert worker.read(PARENT/"complete.json")["files"][name]==hashes[str(PARENT/name)]
        assert hashes[str(src/"rank_risk_parent.py")]==parent_manifest[str(PARENT/"source/rank_risk_parent.py")]
        worker.write(manifest,dict(attempt=attempt,files=hashes,python=sys.version,versions={p:importlib.metadata.version(p) for p in ("pandas","numpy","torch","pyarrow","scikit-learn","threadpoolctl")}))
        jobs=[]
        for stage,products in (("preflight",["ready.json"]),("train",["tree.pkl","net.pt","fit.json"]),("validation",["selection.json","validation_metrics.csv"]),("history",["complete.json","test_metrics.csv"])):
            jobs.append(dict(id=f"cross_rank_{attempt}_{stage}",attempt="cross-rank-"+attempt,priority=64,cwd=str(src),resource="cpu",
                        commands=[[sys.executable,"-B","-u",str(src/Path(__file__).name),stage]],hash_manifest=str(manifest),
                        resume_safe=True,needs_states=[jobs[-1]["id"]] if jobs else ["rank_risk_a005_history"],
                        outputs=[str(out/p) for p in products],env=dict(QUANT_PROJECT_ROOT=str(ROOT),OMP_NUM_THREADS="4",PYTHONDONTWRITEBYTECODE="1")))
        worker.validate_jobs(worker.original.scan_jobs(central)+jobs);worker.write(jobfile,jobs)
    for job in worker.read(jobfile):worker.publish_job(central,job)
    print(jobfile)


if __name__=="__main__":
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        if sys.argv[1]=="publish":publish(sys.argv[2])
        else:{"preflight":preflight,"train":train,"validation":lambda:evaluate("validation"),"history":lambda:evaluate("test")}[sys.argv[1]]()
