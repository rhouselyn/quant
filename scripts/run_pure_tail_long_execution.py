"""Apply a no-trade region to the pure-long backbone trained on portfolio tail losses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pure_sleeve_study as pure
import run_pure_backbone_execution as cost
import run_pure_daily_backbone as daily
import run_pure_long_net_training as parent
import run_pure_long_persistence as stocknet
import weekly_policy_study as study
from run_cross_rank_expert import save,sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
MODEL=ROOT/"outputs/pure_long_net_training_v1/a001"
PENALTIES={"NEAR10":.10,"NEAR25":.25,"NEAR40":.40}


def proposal(phase,days,base,pack=None):
    if phase=="validation":
        p=MODEL/"validation_orders.parquet"
        assert sha(p)==pure.read(MODEL/"complete.json")["files"][p.name]
        z=pd.read_parquet(p,filters=[("rule","=","TAIL")])
        return {d:g.set_index("symbol").desired for d,g in z.groupby("date")}
    if pack is None:
        pack=stocknet.get_cache()
    ids=pd.Index(pack["names"])
    dates=pd.DatetimeIndex(pack["dates"])
    pos=dates.searchsorted(days,side="right")-1
    fit=pure.read(MODEL/"fit.json")
    nets=[]
    for seed in parent.SEEDS:
        key=f"TAIL_{seed}"
        p=MODEL/(key+".pt")
        assert sha(p)==fit[key]["weights"]
        n=stocknet.Retainer().eval()
        n.load_state_dict(torch.load(p,weights_only=True)["net"])
        nets.append(n)
    outputs={}
    with torch.no_grad():
        for d,i in zip(days,pos):
            w=base[d].copy()
            s=ids.get_indexer(w.index)
            assert min(s)>=0
            x=torch.from_numpy(pack["x"][(i+parent.OFFSETS)[:,None],s].transpose(1,0,2).copy())
            known=(x[:,:,-1].mean(1)>=.75)&x[:,-1,-1].bool()
            if known.sum()>=2:
                v=torch.stack([n(x[known])[:,0] for n in nets]).mean(0)
                share=parent.weights(v).double().numpy()
                part=np.flatnonzero(known.numpy())
                w.iloc[part]=share/share.sum()*w.iloc[part].sum()
            outputs[d]=w
    return outputs


def evaluate(phase):
    if phase=="validation":
        rules=list(PENALTIES)
    else:
        r=pure.read(OUT/"selection.json")
        assert r["metrics"]==sha(OUT/"validation_metrics.csv") and r["fit"]==sha(OUT/"fit.json")
        rules=[r["selected"]["L"]] if r["selected"]["L"] else []
    dates=pd.DatetimeIndex(sorted(pure.incumbent(phase,"L")[0].date.unique()))
    frame,schedule,_=study.phase_inputs(phase,pd.Series(0.,index=dates))
    daily.OUT=OUT
    ref=daily.long_reference(phase,dates,frame,schedule)
    out={"L":[ref]}
    trace=[]
    if rules:
        base={d:g.set_index("symbol").desired.sort_index() for d,g in ref[1].groupby("date")}
        plans=proposal(phase,dates,base)
        for k in rules:
            previous=pd.Series(dtype=float)
            orders={}
            for d in dates:
                b=base[d]
                w=cost.project(b,plans[d],previous,PENALTIES[k])
                orders[d]={(1,n):v for n,v in w.items()}
                trace.extend((d,k,n,b[n],plans[d][n],v) for n,v in w.items())
                previous=w
            out["L"].append(study.ledger(OUT,phase,"L_"+k,frame,schedule,orders))
    save(OUT/(phase+"_orders.parquet"),lambda p:pd.DataFrame(trace,columns=[
        "date","rule","symbol","base","proposed","target"]).to_parquet(p,index=False))
    pure.finish(OUT,phase,out)


def ready():
    for name in ("TAIL_42","TAIL_43"):
        assert sha(MODEL/(name+".pt"))==pure.read(MODEL/"fit.json")[name]["weights"]
    b=pd.Series(np.full(20,.05))
    p=b*np.linspace(.6,1.4,20)
    for weight in PENALTIES.values():
        v=cost.project(b,p,b,weight)
        assert np.isclose(v.sum(),1.,rtol=0,atol=2e-13)
        assert (v-p).abs().sum()>0
    pure.dump(OUT/"fit.json",dict(models=sha(MODEL/"fit.json"),penalties=PENALTIES))


def publish():
    deps=[MODEL/"source"/n for n in ("run_pure_long_net_training.py","run_pure_long_persistence.py","run_pure_daily_backbone.py",
                                      "pure_sleeve_study.py","run_cross_rank_expert.py","rank_risk_parent.py")]
    deps.append(ROOT/"outputs/pure_backbone_execution_v1/a002/source/run_pure_backbone_execution.py")
    files=[*pure.inputs(),daily.PAIR43,*[daily.RANKS/p/"ranks.parquet" for p in ("validation","test")],
           *[MODEL/n for n in ("TAIL_42.pt","TAIL_43.pt","fit.json","complete.json","validation_orders.parquet")],
           parent.BASE/"panel.npz",parent.BASE/"data.json"]
    study.publish("pure_tail_long_execution","a001",Path(__file__),ROOT/"docs/research_20261204_pure_tail_long_execution_protocol.md",
                  deps,files,{"preflight":["fit.json"],"validation":["selection.json","validation_orders.parquet"],
                              "history":["complete.json","test_metrics.csv"]},prerequisite="pure_long_net_training_a001_history")


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    a=sys.argv[1]
    if a in ("publish","preflight"):
        {"publish":publish,"preflight":ready}[a]()
    else:
        evaluate("test" if a=="history" else a)

