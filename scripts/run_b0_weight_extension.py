"""Extend B0's original pure-long roster and its independently validated weight model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import hybrid_book_benchmark as bench
import pure_sleeve_study as pure
import run_pure_hybrid_rosters as transfer
import run_pure_tail_long_execution as model
import run_pure_backbone_extension as price
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
DATA=ROOT/"outputs/weekly_extension_v1/a001"
LIB=ROOT/"outputs/optimizer_activation_v1/frozen_source"
TAPE=ROOT/"outputs/p6_reference_extension_v1/a002"
PARENT=ROOT/"outputs/pure_hybrid_rosters_v1/a001"
ORIGIN=ROOT/"outputs/linear_seed_ensemble_v1/report/weekly.parquet"
RANKS=ROOT/"outputs/rank_ensemble_v1/B0/test/ranks.parquet"
SEEDS=tuple(range(42,47))
EXTRA=pd.date_range("2026-10-09","2026-11-20",freq="W-FRI")


def member(seed):
    name=f"research_B0_F0_s{seed}_a1"
    if seed==42:
        root=ROOT/"outputs/dataset_v2/standard_v1"
        run=ROOT/"outputs/dataset_v2/exploratory_F0/runs"/name
        return run,root/"scores"/name/"test.parquet",root/"selections"/name/"lock.json"
    root=ROOT/"outputs/rolling_anchor_seeds_v1"/f"seed{seed}/B0"
    run=ROOT/"outputs/kit_transfer_seed_v1/runs"/name if seed in (43,44) else root/"encoder2018/runs"/name
    return run,root/"direct_scores/test.parquet",root/"direct_selection/lock.json"


def preflight():
    assert pure.read(PARENT/"complete.json")["accepted"]["L"]=="L_TAIL40"
    assert sha(TAPE/"execution.parquet")==pure.read(TAPE/"execution.json")["frame"]
    assert pure.read(DATA/"complete.json")["snapshot"]==sha(DATA/"snapshot/manifest.json")
    for s in SEEDS:
        run,scores,lock=member(s)
        meta=pure.read(scores.with_suffix(".json"))
        assert sha(scores)==meta["scores_sha256"] and sha(lock)==meta["lock_sha256"]
        for n in ("config","preprocessing"):
            file=run/(n+(".yaml" if n=="config" else ".json"))
            assert sha(file)==meta[n+"_sha256"]
        for i in pure.read(lock)["long_epochs"]:
            assert sha(run/f"epoch_{i}.pt")==meta["checkpoint_sha256"][str(i)]
    pure.dump(OUT/"ready.json",dict(seeds=SEEDS,model=sha(PARENT/"complete.json")))


def score(seed):
    sys.path[:0]=[str(LIB/"scripts"),str(LIB/"src")]
    import score_dataset_standard as original
    from eval_weekly_architecture import fuse_epochs
    run,arch,lock=member(seed)
    snap=DATA/"snapshot"
    cfg=yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    cfg.update(cache_path=str(snap/"weekly.parquet"),market_path=str(snap/"market_features.csv"),
               universe_path=str(snap/"universe.csv"),scores_only=True,
               frozen_preprocessing=pure.read(run/"preprocessing.json"))
    z=original.arrays(cfg)
    pos=pd.DatetimeIndex(z[6]).get_indexer(EXTRA)
    assert min(pos)>=0 and (np.diff(pos)==1).all()
    net=original.build_model(cfg,z[8],z[9]).cpu().eval()
    epochs=pure.read(lock)["long_epochs"]
    out=[]
    for e in epochs:
        net.load_state_dict(torch.load(run/f"epoch_{e}.pt",map_location="cpu",weights_only=True))
        v=original.predict(net,z,cfg,pos[0],pos[-1]+1,torch.device("cpu"))
        out.append(v[["date","symbol","score"]].assign(epoch=e))
    combined=pd.concat(out,ignore_index=True)
    combined["date"]=pd.to_datetime(combined.date)
    keys=["date","symbol","epoch"]
    old=pd.read_parquet(arch,columns=[*keys,"score"]).query("epoch in @epochs").copy()
    old["date"]=pd.to_datetime(old.date)
    overlap=EXTRA[:4]
    old=old[old.date.isin(overlap)].set_index(keys).sort_index()
    use=combined[combined.date.isin(overlap)].set_index(keys).sort_index()
    assert len(use)==len(overlap)*len(z[7])*len(epochs) and old.index.equals(use.index)
    archived=old.loc[use.index]
    np.testing.assert_allclose(use.score,archived.score,atol=2e-5,rtol=1e-4,equal_nan=True)
    r=fuse_epochs(combined,epochs)
    p=OUT/f"seed{seed}.parquet"
    save(p,lambda q:r.to_parquet(q,index=False))
    pure.dump(OUT/f"seed{seed}.json",dict(rows=len(r),checks=len(use),scores=sha(p)))


def replay():
    day_ranks=[]
    for s in SEEDS:
        p=OUT/f"seed{s}.parquet"
        assert sha(p)==pure.read(OUT/f"seed{s}.json")["scores"]
        x=pd.read_parquet(p).dropna(subset=["score"])
        x=x.sort_values(["date","score","symbol"],ascending=[True,False,True])
        day_ranks.append(x.assign(rank=x.groupby("date").cumcount()).set_index(["date","symbol"])["rank"])
    r=pd.concat(day_ranks,axis=1);assert r.notna().all().all()
    sums=r.sum(1).rename("sum_rank").reset_index().sort_values(["date","sum_rank","symbol"])
    original=pd.read_parquet(RANKS,filters=[("mode","=","direct"),("side","=","long"),("long_n","=",0)])
    for d in EXTRA[:3]:
        expected=list(original[original.date.eq(d)].sort_values(["mean_rank","symbol"]).symbol.head(20))
        assert expected==sums[sums.date.eq(d)].symbol.head(20).tolist()
    old=transfer.roster("test")["L"]
    new=transfer.targets(sums.groupby("date").head(20),.05)
    old.update({d:row for d,row in new.items() if d not in old})
    tape=pd.read_parquet(study.ORDERS/"test"/study.TAG/"L20.parquet")
    ext=pd.read_parquet(TAPE/"execution.parquet")
    tape=pd.concat([tape,ext[~ext.date.isin(tape.date)]],ignore_index=True)
    schedule=tape[["date","entry_at","exit_at"]].drop_duplicates().sort_values("date")
    dates=pd.DatetimeIndex(schedule.date)
    assert len(dates)==301 and dates[-1]==EXTRA[-1]
    transfer.daily.OUT=transfer.PRE
    pack=price.extended_panel(DATA/"hfq.parquet",dates[-1],transfer.daily.get_panel())
    candidate=transfer.long_scores(pack,dates,old)
    published=pd.read_parquet(PARENT/"test_weights.parquet",filters=[("arm","=","L_TAIL40")]).set_index(["date","symbol"]).target
    rebuilt=pd.concat(candidate,names=["date","symbol"])
    np.testing.assert_allclose(rebuilt.loc[published.index],published,atol=1e-12,rtol=0)
    ledgers=[study.ledger(OUT,"extra",a,tape,schedule,transfer.as_orders(dates,v,1)) for a,v in (("B0",old),("TAIL40",candidate))]
    w=pd.concat([a for a,_ in ledgers],ignore_index=True);e=pd.concat([b for _,b in ledgers],ignore_index=True)
    cols=["net","gross_ret","long_w","short_w","borrow_cost","trading_cost","turnover"]
    expected=pd.read_parquet(ORIGIN,filters=[("phase","=","test"),("arm","=","B0_direct"),("book","=","L20"),("seed","=",-1)])
    expected=expected.rename(columns={"trade_bps":"fee"}).assign(arm="B0").set_index(["arm","fee","date"])
    joined=w.set_index(["arm","fee","date"])
    np.testing.assert_allclose(joined.loc[expected.index,cols],expected[cols],atol=1e-12,rtol=0)
    saved=pd.read_parquet(PARENT/"test_weeks.parquet",filters=[("arm","=","L_TAIL40")]).assign(arm="TAIL40").set_index(["arm","fee","date"])
    np.testing.assert_allclose(joined.loc[saved.index,cols],saved[cols],atol=1e-12,rtol=0)
    for name,g in (("weeks.parquet",w),("events.parquet",e),("b0_ranks.parquet",sums)):
        save(OUT/name,lambda q:g.to_parquet(q,index=False))
    from rank_risk_parent import independently_calculated
    summary=[]
    for (a,fee),g in w.groupby(["arm","fee"]):
        for key,span in (("all",g),("added6",g.tail(6))):
            summary.append(dict(arm=a,fee=int(fee),period=key,weekly_bps=span.net.mean()*1e4,
                                **independently_calculated(span)))
    pure.dump(OUT/"complete.json",dict(results=summary,old_weights=len(published),
                                     files={n:sha(OUT/n) for n in ("b0_ranks.parquet","weeks.parquet","events.parquet")}))


def publish():
    r=PARENT/"source"
    deps=[r/n for n in ("run_pure_hybrid_rosters.py","hybrid_book_benchmark.py","run_pure_daily_backbone.py",
                        "run_pure_tail_long_execution.py","run_pure_backbone_extension.py","run_pure_long_persistence.py",
                        "run_pure_backbone_execution.py","run_pure_long_net_training.py","pure_sleeve_study.py",
                        "run_cross_rank_expert.py","rank_risk_parent.py")]
    files=[DATA/"hfq.parquet",DATA/"complete.json",*[p for p in (DATA/"snapshot").iterdir() if p.is_file()],
           bench.BENCH/"test.json",bench.BENCH/"test_orders.parquet",ORIGIN,RANKS,
           TAPE/"execution.json",TAPE/"execution.parquet",PARENT/"complete.json",PARENT/"test_weights.parquet",PARENT/"test_weeks.parquet",
           transfer.PRE/"panel.npz",transfer.PRE/"data.json",
           *[model.MODEL/n for n in ("fit.json","TAIL_42.pt","TAIL_43.pt")]]
    files.extend(sorted((LIB/"src/quant_mvp").glob("*.py")))
    files.extend(sorted((LIB/"scripts").glob("*.py")))
    for seed in SEEDS:
        run,src,lock=member(seed)
        files.extend([src,src.with_suffix(".json"),lock,run/"config.yaml",run/"preprocessing.json",
                      *[run/f"epoch_{i}.pt" for i in pure.read(lock)["long_epochs"]]])
    stages={"preflight":["ready.json"],**{f"s{s}":[f"seed{s}.json",f"seed{s}.parquet"] for s in SEEDS},
            "replay":["complete.json","weeks.parquet"]}
    study.publish("b0_weight_extension","a002",Path(__file__),ROOT/"docs/research_20261204_b0_weight_extension_a002.md",
                  deps,files,stages,prerequisite=["pure_hybrid_rosters_a001_history","p6_reference_extension_a002_replay"])


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("publish","preflight","replay"):
        {"publish":publish,"preflight":preflight,"replay":replay}[a]()
    else:
        score(int(a[1:]))

