"""Train a stock-level pure-long ranker with four identifiable comparison stocks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn import functional as F

import run_pair43_extension as ext
import pure_sleeve_study as pure
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
ASSETS,FINAL,_=ext.member(43)
TRAIN=ROOT/"outputs/dataset_v2/snapshots/BQ_F0_r2"
SNAPS=ROOT/"outputs/dataset_v2/standard_v1/snapshots"
PAIR=ROOT/"outputs/rank_ensemble_v1/PAIR_REPLACE"
SEEDS=(42,43)
MODES=("POINT","FOUR","GATED")
RULES=(*MODES,"LOCAL","DIRECT")
PERCENTILES=np.array([.15,.35,.65,.85])


def folds():
    return pure.read(ASSETS/"vectors/train.json")["models"]


def spec(kind):
    if kind in ("2010","2014"):
        m=next(m for m in folds() if m["cutoff"].startswith(kind))
        return Path(m["run"]),TRAIN,ASSETS/f"anchor_vectors/train_{kind}.npy"
    return FINAL,SNAPS/("validation" if kind=="validation" else "history"),ASSETS/"anchor_vectors/final2018.npy"


def daylist(kind):
    if kind in ("2010","2014"):
        v=pd.read_parquet(TRAIN/"sessions.parquet",columns=["date"]).date
        return pd.DatetimeIndex(v[(v.dt.year>=int(kind))&(v.dt.year<int(kind)+4)])
    w=pure.incumbent(kind,"L")[0]
    return pd.DatetimeIndex(w.date.unique()).sort_values()


def export(kind):
    build_model,arrays,make_batch,_,_=ext.activate()
    run,snapshot,anchor=spec(kind)
    cfg=yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    cfg.update(cache_path=str(snapshot/"weekly.parquet"),market_path=str(snapshot/"market_features.csv"),
               universe_path=str(snapshot/"universe.csv"),scores_only=True,frozen_preprocessing=pure.read(run/"preprocessing.json"))
    data=arrays(cfg)
    net=build_model(cfg,data[8],data[9]).cpu().eval()
    net.load_state_dict(torch.load(run/"epoch_8.pt",map_location="cpu",weights_only=True))
    kernel=torch.from_numpy(np.load(anchor))
    dates=daylist(kind)
    ix=pd.DatetimeIndex(data[6]).get_indexer(dates)
    assert min(ix)>=0 and pd.Timestamp(cfg["fit_cutoff"]).tz_localize(None)<=dates.min()
    directory=OUT/("chunks_"+kind)
    directory.mkdir(exist_ok=True)
    chunks=[]
    with torch.inference_mode():
        for begin in range(0,len(ix),8):
            ids=ix[begin:begin+8]
            part=directory/f"{begin:03d}.npz"
            if not part.exists():
                _,z,score,_=net(*make_batch(data,ids,cfg,torch.device("cpu")))
                proj=(F.normalize(z,dim=-1)@kernel.T).numpy()
                def write(p):
                    with p.open("wb") as f:
                        np.savez_compressed(f,z=proj,score=score.numpy(),ok=data[4][ids],days=dates[begin:begin+len(ids)].to_numpy())
                save(part,write)
            with np.load(part) as f:
                np.testing.assert_array_equal(f["days"],dates[begin:begin+len(ids)])
                assert np.isfinite(f["z"][f["ok"]]).all()
            chunks.append(dict(name=part.name,sha=sha(part)))
    pure.dump(OUT/(kind+".json"),dict(chunks=chunks,days=len(dates),symbols=list(data[7]),model=sha(run/"epoch_8.pt")))


def load_data(kind):
    meta=pure.read(OUT/(kind+".json"))
    rows=[]
    for part in meta["chunks"]:
        path=OUT/("chunks_"+kind)/part["name"]
        assert sha(path)==part["sha"]
        with np.load(path) as f:
            rows.append({k:f[k] for k in f.files})
    return {**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]},"symbols":np.array(meta["symbols"])}


def reference_stocks(scores,ok):
    ids=np.flatnonzero(ok&np.isfinite(scores))
    ordered=ids[np.argsort(-scores[ids],kind="stable")]
    return ordered[np.rint((len(ordered)-1)*PERCENTILES).astype(int)]


class LandmarkRanker(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.encode=nn.Sequential(nn.Linear(128,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        self.point=nn.Linear(32,1)
        self.compare=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        self.gate=nn.Sequential(nn.Linear(64,24),nn.GELU(),nn.Linear(24,1))
        self.prior=nn.Parameter(torch.zeros(4))

    def forward(self,stock,witness,context):
        a=self.encode(stock)
        b=self.encode(witness)
        if self.mode=="POINT":
            margin=self.point(a)-self.point(b).transpose(1,2)
        else:
            aa=a[:,:,None].expand(-1,-1,4,-1)
            bb=b[:,None].expand(-1,a.shape[1],-1,-1)
            margin=(self.compare(torch.cat((aa,bb),-1))-self.compare(torch.cat((bb,aa),-1))).squeeze(-1)
        if self.mode=="GATED":
            market=self.encode(context)[:,None].expand_as(b)
            weight=torch.softmax(self.gate(torch.cat((b,market),-1)).squeeze(-1)+self.prior,dim=-1)
        else:
            weight=torch.full_like(margin[:,0],.25)
        return (margin*weight[:,None]).sum(-1),margin,weight


def train(mode,seed):
    left,right=(load_data(k) for k in ("2010","2014"))
    np.testing.assert_array_equal(left["symbols"],right["symbols"])
    symbols=left["symbols"]
    d={k:np.concatenate([left[k],right[k]]) for k in ("days","ok","z","score")}
    del left,right
    f=pd.read_parquet(TRAIN/"labels.parquet",columns=["date","symbol","valid","ret","entry_at","exit_at","label_available_at"])
    f=f[f.valid&f.entry_at.lt(f.exit_at)&f.exit_at.le(f.label_available_at)&f.label_available_at.lt(pd.Timestamp("2018",tz="Asia/Shanghai"))]
    y=100*np.expm1(f.pivot(index="date",columns="symbol",values="ret").reindex(index=d["days"],columns=symbols).to_numpy(dtype="float32"))
    y=np.clip(y,-40,40)
    examples=[]
    for i in range(len(y)):
        ok=d["ok"][i]
        eligible=np.flatnonzero(ok&np.isfinite(y[i]))
        if len(eligible)<64:
            continue
        refs=reference_stocks(d["score"][i],ok)
        if not np.isfinite(y[i,refs]).any():
            continue
        best=eligible[np.argsort(-d["score"][i,eligible],kind="stable")[:64]]
        examples.append((i,eligible,best,refs,d["z"][i,ok].mean(0)))
    torch.manual_seed(seed)
    model=LandmarkRanker(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.02)
    path=OUT/f"{mode}{seed}.pt"
    start=0
    if path.exists():
        ck=torch.load(path,weights_only=True)
        model.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);start=ck["step"]
    for step in range(start,600):
        rng=np.random.default_rng(seed+step*111)
        data=[[] for _ in range(5)]
        for j in rng.integers(len(examples),size=8):
            i,pool,top,refs,ctx=examples[j]
            indices=np.r_[rng.choice(pool,32,replace=False),rng.choice(top,32,replace=False)]
            for a,v in zip(data,(d["z"][i,indices],d["z"][i,refs],ctx,y[i,indices],y[i,refs])):
                a.append(v)
        x,w,ctx,ys,yr=[torch.from_numpy(np.stack(v)) for v in data]
        score,margin,_=model(x,w,ctx)
        gap=ys[:,:,None]-yr[:,None]
        seen=torch.isfinite(gap)
        direct=F.huber_loss(margin[seen],gap[seen],delta=4.)
        centered=F.huber_loss(score-score.mean(1,keepdim=True),ys-ys.mean(1,keepdim=True),delta=4.)
        dg=ys[:,:32]-ys[:,32:]
        ranking=(F.softplus(-dg.sign()*(score[:,:32]-score[:,32:]))*dg.abs().clamp(max=8)/4).mean()
        loss=.35*direct+centered+.5*ranking
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        if (step+1)%100==0:
            save(path,lambda p:torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),step=step+1),p))
            print(mode,seed,step+1,float(loss.detach()),flush=True)
    pure.dump(OUT/f"{mode}{seed}.json",dict(weights=sha(path),training_weeks=len(examples),seed=seed,steps=600))


def forecasts(d,mode):
    models=[]
    for seed in SEEDS:
        path=OUT/f"{mode}{seed}.pt"
        assert sha(path)==pure.read(OUT/"fit.json")[mode+str(seed)]["weights"]
        net=LandmarkRanker(mode).eval()
        net.load_state_dict(torch.load(path,weights_only=True)["net"])
        models.append(net)
    totals={}
    with torch.inference_mode():
        for i,ts in enumerate(d["days"]):
            ok=d["ok"][i]
            refs=reference_stocks(d["score"][i],ok)
            x=torch.from_numpy(d["z"][i,ok])[None]
            w=torch.from_numpy(d["z"][i,refs])[None]
            outputs=[net(x,w,x.mean(1)) for net in models]
            parts=np.mean([(m*g[:,None]).squeeze(0).numpy() for _,m,g in outputs],axis=0)
            f=pd.DataFrame(parts,index=d["symbols"][ok],columns=[str(v) for v in d["symbols"][refs]])
            totals[pd.Timestamp(ts)]=f
    return totals


def evaluate(phase):
    if phase=="validation":
        rules=RULES
    else:
        lock=pure.read(OUT/"selection.json")
        assert lock["fit"]==sha(OUT/"fit.json") and lock["metrics"]==sha(OUT/"validation_metrics.csv")
        rules=[lock["selected"]["L"]] if lock["selected"]["L"] else []
    days=daylist(phase)
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=days))
    r=pd.read_parquet(PAIR/phase/"ranks.parquet",filters=[("mode","=","full"),("side","=","long"),("long_n","=",0)],columns=["date","symbol","rank_43"])
    groups={d:g.sort_values(["rank_43","symbol"]).symbol.tolist() for d,g in r.groupby("date")}
    primary={d:{(1,s):.05 for s in groups[d][:20]} for d in days}
    reference=study.ledger(OUT,phase,"L",frame,schedule,primary)
    old=pd.read_parquet(ext.AUDIT/"weeks.parquet",filters=[("ranking","=","rank_43"),("phase","=",phase)]).set_index(["fee","date"])
    wk=reference[0].set_index(["fee","date"])
    np.testing.assert_allclose(wk.net,old.loc[wk.index,"net"],rtol=0,atol=1e-12)
    books={"L":[reference]}
    if rules:
        if phase=="test":
            export(phase)
        data=load_data(phase)
        trace=[]
        for m in sorted({k if k in MODES else "GATED" for k in rules}):
            pred=forecasts(data,m)
            for k in [k for k in rules if (k if k in MODES else "GATED")==m]:
                order={}
                for day in days:
                    f=pred[day]
                    scored=f.sum(1)
                    original=groups[day][:20]
                    if k=="DIRECT" or k=="LOCAL":
                        pool=groups[day] if k=="DIRECT" else groups[day][:60]
                        val=scored.reindex(pool)
                        assert val.notna().all()
                        alt=pd.Series(.05,index=val.sort_index().sort_values(ascending=False,kind="stable").head(20).index)
                        pos=alt if k=="DIRECT" else pd.Series(.05,index=original).add(alt,fill_value=0)*.5
                    else:
                        v=scored.reindex(original)
                        assert v.notna().all()
                        pos=1+.5*((v.rank()-1)/19*2-1)
                        pos=pos/pos.sum()
                    order[day]={(1,s):v for s,v in pos.items()}
                    for s,v in pos.items():
                        trace.extend((day,k,s,v,witness,pay) for witness,pay in f.loc[s].items())
                books["L"].append(study.ledger(OUT,phase,"L_"+k,frame,schedule,order))
        save(OUT/f"{phase}_opponents.parquet",lambda p:pd.DataFrame(trace,columns=["date","rule","symbol","weight","opponent","contribution"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,books)


def preflight():
    torch.manual_seed(42)
    x=torch.randn(3,12,128);w=x[:,:4]
    for m in MODES:
        net=LandmarkRanker(m)
        score,gap,mix=net(x,w,x.mean(1))
        torch.testing.assert_close(gap[:,:4],-gap[:,:4].transpose(1,2))
        torch.testing.assert_close(score,(gap*mix[:,None]).sum(-1))
        torch.testing.assert_close(mix.sum(-1),torch.ones(3))
    for m in [*folds(),pure.read(ASSETS/"vectors/test.json")["models"][0]]:
        run=Path(m["run"])
        assert sha(run/"epoch_8.pt")==m["checkpoint_sha256"] and sha(run/"preprocessing.json")==m["preprocessing_sha256"]
    pure.dump(OUT/"ready.json",dict(original_43_epochs=True,additive_peer_attribution=True,antisymmetric=True))


def publish():
    files=[*pure.inputs(),ext.AUDIT/"weeks.parquet",ASSETS/"vectors/train.json",ASSETS/"vectors/test.json"]
    for k in ("2010","2014","validation","test"):
        run,snap,anchor=spec(k)
        files.extend([anchor,*[run/n for n in ("config.yaml","preprocessing.json","epoch_8.pt")],*snap.iterdir()])
    for ph in ("validation","test"):
        files.append(PAIR/ph/"ranks.parquet")
    ext.activate()
    files+=[p for p in sorted({Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,"__file__",None)}) if ext.LIB in p.parents and p.is_file()]
    deps=[ROOT/"scripts"/n for n in ("run_pair43_extension.py","pure_sleeve_study.py","run_cross_rank_expert.py")]
    deps.append(ROOT/"outputs/rank_risk_v1/a005/source/rank_risk_parent.py")
    stages={"preflight":["ready.json"],"v2010":["2010.json"],"v2014":["2014.json"],"vvalidation":["validation.json"]}
    for m in MODES:
        for s in SEEDS:
            k=m+str(s);stages[k]=[k+".pt",k+".json"]
    stages.update(lock=["fit.json"],validation=["selection.json","validation_opponents.parquet"],history=["complete.json","test_metrics.csv"])
    study.publish("pure_landmark_ranker","a001",Path(__file__),ROOT/"docs/research_20261204_pure_landmark_ranker_protocol.md",deps,list(dict.fromkeys(files)),stages,prerequisite="pair43_extension_a001_replay")


if __name__=="__main__":
    torch.set_num_threads(3)
    a=sys.argv[1]
    if a in ("preflight","publish"):
        {"preflight":preflight,"publish":publish}[a]()
    elif a in ("v2010","v2014","vvalidation"):
        export(a[1:])
    elif a=="lock":
        pure.dump(OUT/"fit.json",{m+str(s):pure.read(OUT/f"{m}{s}.json") for m in MODES for s in SEEDS})
    elif a in ("history","validation"):
        evaluate("test" if a=="history" else a)
    else:
        train(a[:-2],int(a[-2:]))
