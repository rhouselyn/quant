"""Compare feature counts on exactly the same broad index and trading-leg targets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import run_market_bar as parent
import weekly_policy_study as study
from run_cross_rank_expert import save

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
PARENT = ROOT/"outputs/market_bar_v1/a001"
SIX = ["bar_"+s for s in ("ret1","ret5","ret20","vol20","close_pos","amount_z20")]


def dump(name,data):
    save(OUT/name,lambda p:p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8"))


def context(old):
    extra=pd.read_parquet(PARENT/"context.parquet").reindex(old.index,method="ffill",tolerance=pd.Timedelta(days=14))
    return old[parent.OLD].join(extra)


def frozen():
    return json.loads((PARENT/"fit.json").read_text())


def preflight():
    fits=frozen()["models"]
    assert len(fits["BAR30"]["names"])==30 and set(SIX)<=set(fits["BAR30"]["names"])
    dump("ready.json",dict(features=SIX))


def scaled(f,p):
    return parent.scale(f[p["names"]].to_numpy(),np.array(p["med"]),np.array(p["iqr"]))


def train():
    reg=frozen()
    base=pd.read_parquet(parent.OOF/"oof_training.parquet").set_index("date").sort_index()
    f=context(base).dropna();assert len(f)==reg["weeks"]
    y=base.loc[f.index,"long"].gt(base.loc[f.index,"short"]).astype(int)
    params=reg["models"]["BAR30"]
    x=scaled(f,params)
    pca=PCA(n_components=6,svd_solver="full").fit(x)
    ix=[params["names"].index(s) for s in SIX]
    fit={}
    for name,z in (("PICK6",x[:,ix]),("PCA6",pca.transform(x))):
        m=LogisticRegression(C=.1,solver="lbfgs",max_iter=1000,tol=1.e-9).fit(z,y)
        assert m.n_iter_[0]<1000
        fit[name]=dict(coef=m.coef_[0].tolist(),bias=float(m.intercept_[0]))
    dump("fit.json",dict(ix=ix,models=fit,center=pca.mean_.tolist(),components=pca.components_.tolist(),
                         variance=pca.explained_variance_ratio_.tolist(),weeks=len(f)))


def validate():
    signal=study.calendar("validation");frame,schedule,rosters=study.phase_inputs("validation",signal)
    y=parent.leg_label(frame,schedule,rosters,signal).sort_index()
    old=pd.read_csv(parent.DATA/"validation/market_features.csv",parse_dates=["date"]).set_index("date")
    f=context(old.loc[y.index]);reg=frozen()["models"]
    pred={name:parent.probability(f,reg[name]) for name in ("OLD6","BAR30")}
    p=json.loads((OUT/"fit.json").read_text());x=scaled(f,reg["BAR30"])
    for name,z in (("PICK6",x[:,p["ix"]]),("PCA6",(x-np.array(p["center"]))@np.array(p["components"]).T)):
        m=p["models"][name];pred[name]=1/(1+np.exp(-(z@np.array(m["coef"])+m["bias"])))
    t=pd.DataFrame(pred,index=y.index).assign(label=y)
    save(OUT/"validation_scores.csv",lambda path:t.rename_axis("date").to_csv(path))
    n=len(y);rng=np.random.default_rng(42);starts=rng.integers(0,n-7,size=(5000,int(np.ceil(n/8))))
    ix=(starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]
    labels=y.to_numpy()[ix];positives=labels.sum(axis=1);assert ((positives>0)&(positives<n)).all()
    metric={};boot={}
    for name,s in pred.items():
        ranks=rankdata(s[ix],axis=1,method="average")
        boot[name]=((labels*ranks).sum(axis=1)-positives*(positives+1)/2)/(positives*(n-positives))
        metric[name]=dict(auc=roc_auc_score(y,s),brier=brier_score_loss(y,s),accuracy=float(np.mean((s>.5)==y)))
    reference=pd.read_csv(PARENT/"validation_prediction.csv").set_index("arm")
    for name in ("OLD6","BAR30"):
        np.testing.assert_allclose(list(metric[name].values()),reference.loc[name,["auc","brier","accuracy"]].to_numpy(float),atol=1.e-12,rtol=0)
    ci={}
    for a,b in (("BAR30","OLD6"),("BAR30","PICK6"),("BAR30","PCA6"),("PICK6","OLD6"),("PCA6","PICK6")):
        ci[a+"-"+b]=[metric[a]["auc"]-metric[b]["auc"],*np.quantile(boot[a]-boot[b],[.025,.975]).tolist()]
    dump("complete.json",dict(weeks=n,metrics=metric,paired_auc=ci,pca_variance=sum(p["variance"])))


def publish(attempt):
    src=PARENT/"source";deps=[src/name for name in ("rank_risk_parent.py","run_cross_rank_expert.py","run_market_bar.py",
                                                      "market_bar_inputs.py","prepare_hierarchy_580_mon.py")]
    files=[PARENT/"context.parquet",PARENT/"fit.json",PARENT/"selection.json",PARENT/"validation_prediction.csv",
           parent.OOF/"oof_training.parquet",parent.DATA/"validation/market_features.csv",
           ROOT/"src/quant_mvp/hierarchy_data.py",ROOT/"src/quant_mvp/data.py"]
    study.publish("market_bar_width",attempt,Path(__file__),ROOT/"docs/research_20261202_market_bar_width_protocol.md",
                  deps,files,{"preflight":["ready.json"],"train":["fit.json"],"validation":["validation_scores.csv","complete.json"]},
                  prerequisite="market_bar_a001_validation")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"train":train,"validation":validate}[sys.argv[1]]()
