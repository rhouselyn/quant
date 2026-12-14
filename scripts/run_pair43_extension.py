"""Extend two frozen pure-long rankings using the original encoders and exhaustive stock judges."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
LIB=ROOT/"outputs/optimizer_activation_v1/frozen_source"
DATA=ROOT/"outputs/weekly_extension_v1/a001"
SNAP=DATA/"snapshot"
OLD=ROOT/"outputs/dataset_v2/standard_v1/snapshots/history"
TAPE=ROOT/"outputs/p6_reference_extension_v1/a002"
AUDIT=ROOT/"docs/evidence/20261204_pure_pair43"
RANKS=ROOT/"outputs/rank_ensemble_v1/PAIR_REPLACE/test/ranks.parquet"
DAYS=pd.date_range("2026-10-09","2026-11-20",freq="W-FRI")
KEY=["date","symbol"]
SEEDS=tuple(range(42,47))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def dump(n,v):
    save(OUT/n,lambda p:p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8"))


def member(seed):
    p=ROOT/"outputs"/("rolling_anchor_rerank_v1" if seed==42 else f"rolling_anchor_seeds_v1/seed{seed}")/"PAIR_REPLACE"
    info=read(p/"vectors/test.json")["models"][0]
    return p,Path(info["run"]),info


def activate():
    sys.path[:0]=[str(LIB/"src"),str(LIB/"scripts")]
    from quant_mvp.financial_return import build_model
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import make_batch
    from replay_vector_pair_full import Judge,priority
    return build_model,arrays,make_batch,Judge,priority


def preflight():
    assert read(DATA/"complete.json")["snapshot"]==sha(SNAP/"manifest.json")
    assert read(TAPE/"execution.json")["frame"]==sha(TAPE/"execution.parquet")
    audit=read(AUDIT/"acceptance.json")
    assert all(sha(AUDIT/n)==h for n,h in audit["outputs"].items())
    for s in SEEDS:
        p,run,ids=member(s)
        for n,k in (("config.yaml","config_sha256"),("preprocessing.json","preprocessing_sha256"),("epoch_8.pt","checkpoint_sha256")):
            assert sha(run/n)==ids[k]
        assert sha(p/"report/heads.pt")==read(p/"report/validation_lock.json")["heads_sha256"]
        assert sha(OLD/"manifest.json")==read(p/"vectors/test.json")["snapshot_sha256"]
        a=np.load(p/"anchor_vectors/final2018.npy")
        assert a.shape==(128,128) and np.isfinite(a).all()
    dump("ready.json",dict(seeds=SEEDS,cutoff="2018-01-01",template="PAIR_REPLACE_full",prefix=297))


def score(seed):
    build_model,arrays,make_batch,Judge,priority=activate()
    p,run,_=member(seed)
    cfg=yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    cfg.update(cache_path=str(SNAP/"weekly.parquet"),market_path=str(SNAP/"market_features.csv"),
               universe_path=str(SNAP/"universe.csv"),scores_only=True,frozen_preprocessing=read(run/"preprocessing.json"))
    data=arrays(cfg)
    dates=pd.DatetimeIndex(data[6]);names=np.array(data[7])
    ts=dates.get_indexer(DAYS)
    assert min(ts)>=0 and np.all(np.diff(ts)==1)
    model=build_model(cfg,data[8],data[9]).cpu().eval()
    model.load_state_dict(torch.load(run/"epoch_8.pt",map_location="cpu",weights_only=True))
    anchors=torch.from_numpy(np.load(p/"anchor_vectors/final2018.npy"))
    judge=Judge().cpu().eval()
    judge.load_state_dict(torch.load(p/"report/heads.pt",map_location="cpu",weights_only=True)["long"])
    zcols=[f"z{i}" for i in range(128)]
    scores,rebuilt=[],[]
    with torch.inference_mode():
        for block in (ts[:4],ts[4:]):
            _,z,m,_=model(*make_batch(data,block,cfg,torch.device("cpu")))
            cosine=(torch.nn.functional.normalize(z,dim=-1)@anchors.T).numpy()
            for j,i in enumerate(block):
                obs=data[4][i]
                x=pd.DataFrame(cosine[j,obs],columns=zcols)
                x=x.assign(date=dates[i],symbol=names[obs],encoder_score=m[j,obs].numpy()).sort_values("symbol")
                if dates[i] in DAYS[:3]:
                    rebuilt.append(x)
                x["priority"]=priority(judge,x)
                x=x.sort_values(["priority","symbol"],ascending=[False,True])
                scores.append(x[KEY+["priority"]].assign(rank=np.arange(len(x))))
    prior=pd.concat(rebuilt).set_index(KEY).sort_index()
    del data
    cfg.update(cache_path=str(OLD/"weekly.parquet"),market_path=str(OLD/"market_features.csv"),universe_path=str(OLD/"universe.csv"))
    previous=arrays(cfg)
    old_pos=pd.DatetimeIndex(previous[6]).get_indexer(DAYS[:3])
    assert min(old_pos)>=0
    with torch.inference_mode():
        _,z,m,_=model(*make_batch(previous,old_pos,cfg,torch.device("cpu")))
        cosine=(torch.nn.functional.normalize(z,dim=-1)@anchors.T).numpy()
        prefix=[]
        for j,i in enumerate(old_pos):
            obs=previous[4][i]
            x=pd.DataFrame(cosine[j,obs],columns=zcols)
            prefix.append(x.assign(date=DAYS[j],symbol=np.array(previous[7])[obs],encoder_score=m[j,obs].numpy()))
    bridge=pd.concat(prefix).set_index(KEY).sort_index()
    assert prior.index.equals(bridge.index)
    errors={}
    for cols,label in ((zcols,"cosine"),(["encoder_score"],"score")):
        np.testing.assert_allclose(prior[cols],bridge[cols],rtol=1e-4,atol=3e-5)
        errors[label]=float(np.max(np.abs(prior[cols].to_numpy()-bridge[cols].to_numpy())))
    f=pd.concat(scores,ignore_index=True)
    path=OUT/f"s{seed}.parquet"
    save(path,lambda q:f.to_parquet(q,index=False))
    dump(f"s{seed}.json",dict(rows=len(f),bridge_rows=len(prior),errors=errors,output=sha(path)))


def replay():
    import rank_risk_parent as parent
    parts=[]
    for s in SEEDS:
        p=OUT/f"s{s}.parquet"
        assert sha(p)==read(OUT/f"s{s}.json")["output"]
        parts.append(pd.read_parquet(p).set_index(KEY)["rank"].rename(f"rank_{s}"))
    ranks=pd.concat(parts,axis=1,join="outer").sort_index()
    assert ranks.notna().all().all()
    ranks["mean_rank"]=ranks.mean(axis=1)
    ranks=ranks.reset_index()
    arch=pd.read_parquet(RANKS,filters=[("mode","=","full"),("side","=","long"),("long_n","=",0),("date","in",list(DAYS[:3]))])
    old=arch.set_index(KEY).sort_index()
    new=ranks[ranks.date.isin(DAYS[:3])].set_index(KEY).sort_index()
    assert old.index.equals(new.index)
    cols=[f"rank_{s}" for s in SEEDS]
    differing={k:int(old[k].ne(new[k]).sum()) for k in cols}
    save(OUT/"ranks.parquet",lambda p:ranks.to_parquet(p,index=False))
    complete=read(AUDIT/"acceptance.json")
    old_orders=pd.read_parquet(AUDIT/"events.parquet",filters=[("phase","=","test")])
    old_weeks=pd.read_parquet(AUDIT/"weeks.parquet",filters=[("phase","=","test")])
    assert sha(AUDIT/"events.parquet")==complete["outputs"]["events.parquet"]
    frame=pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet")
    fr=pd.read_parquet(TAPE/"execution.parquet")
    all_frame=pd.concat([frame,fr[~fr.date.isin(frame.date)]],ignore_index=True)
    schedule=all_frame[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    assert len(schedule)==301 and np.array_equal(schedule.exit_at.iloc[:-1],schedule.entry_at.iloc[1:])
    weeks,events=[],[]
    for k in ("rank_43","mean_rank"):
        original=old_orders[old_orders.ranking.eq(k)]
        plan={d:{(1,s):.05 for s in g.symbol} for d,g in original.groupby("date")}
        for d,g in ranks.groupby("date"):
            chosen=g.sort_values([k,"symbol"]).symbol.head(20)
            positions={(1,s):.05 for s in chosen}
            if d in plan:
                assert positions==plan[d],(d,k)
            plan[d]=positions
        for fee,borrow in ((10,.0835),(30,.12)):
            w,e=parent.replay(all_frame,schedule.date,(20,0,1.,0.),fee,borrow,target_picker=lambda g,*_:plan[g.date.iloc[0]])
            before=old_weeks[old_weeks.ranking.eq(k)&old_weeks.fee.eq(fee)].set_index("date")
            fields=["net","gross_ret","turnover","trading_cost","borrow_cost","long_w","short_w"]
            np.testing.assert_allclose(w.set_index("date").loc[before.index,fields],before[fields],rtol=0,atol=1e-12)
            weeks.append(w.merge(schedule,on="date").assign(fee=fee,ranking=k))
            if fee==10:
                events.append(e.assign(ranking=k))
    w=pd.concat(weeks,ignore_index=True)
    e=pd.concat(events,ignore_index=True)
    tail=w[w.date.isin(DAYS[3:])]
    for n,f in (("weeks",w),("events",e),("four_weeks",tail)):
        save(OUT/(n+".parquet"),lambda p:f.to_parquet(p,index=False))
    rows=[dict(ranking=k,fee=int(f),compound=(1+g.net).prod()-1,mean_bps=g.net.mean()*1e4)
          for (k,f),g in tail.groupby(["ranking","fee"])]
    dump("complete.json",dict(comparison=rows,different_bridge_ranks=differing,prefix_weeks=len(before),
                              checked_bridge_orders=6,files={p.name:sha(p) for p in OUT.glob("*.parquet")}))


def publish():
    files=[DATA/"complete.json",*SNAP.iterdir(),*OLD.iterdir(),TAPE/"execution.json",TAPE/"execution.parquet",RANKS,
           *[AUDIT/f for f in ("weeks.parquet","events.parquet","acceptance.json")]]
    for s in SEEDS:
        p,run,_=member(s)
        files.extend([*[run/n for n in ("epoch_8.pt","config.yaml","preprocessing.json")],
                      *[p/n for n in ("vectors/test.json","report/heads.pt","report/validation_lock.json","anchor_vectors/final2018.npy")]])
    activate()
    files+=[p for p in sorted({Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,"__file__",None)}) if LIB in p.parents and p.is_file()]
    stages={"preflight":["ready.json"],**{f"s{s}":[f"s{s}.parquet",f"s{s}.json"] for s in SEEDS},"replay":["complete.json","four_weeks.parquet"]}
    study.publish("pair43_extension","a001",Path(__file__),ROOT/"docs/research_20261204_pair43_extension_protocol.md",
                  [ROOT/"scripts/run_cross_rank_expert.py",ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py"],files,stages,
                  prerequisite="p6_reference_extension_a002_replay")


if __name__=="__main__":
    torch.set_num_threads(2)
    a=sys.argv[1]
    if a in ("preflight","replay","publish"):
        {"preflight":preflight,"replay":replay,"publish":publish}[a]()
    else:
        score(int(a[1:]))
