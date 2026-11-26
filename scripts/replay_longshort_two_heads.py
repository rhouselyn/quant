"""Compare prequential long/short MLP overlays with optional industry sizing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from replay_industry_mlp import CATALOG, RISK, ROOT, STANDARD, TAPE, metrics, paired, phase_proxy
from replay_industry_mlp import pick_targets, publish, replay, score_members, score_pair, snapshot, tilt
from quant_mvp.financial_return import build_model
from quant_mvp.hierarchy_data import arrays

SPEC = (20, 10, .5, .5)
TEMPS = (.01, .02, .05, .10)


@torch.inference_mode()
def make_rows(directory,run,cfg,source):
    pre = json.loads((run/"preprocessing.json").read_text(encoding="utf-8"))
    cfg = dict(cfg,cache_path=str(directory/"weekly.parquet"),market_path=str(directory/"market_features.csv"),
               universe_path=str(directory/"universe.csv"),scores_only=True,frozen_preprocessing=pre)
    data = arrays(cfg)
    model = build_model(cfg,data[8],data[9]).eval()
    model.load_state_dict(torch.load(run/"epoch_3.pt",map_location="cpu",weights_only=True))
    model.requires_grad_(False)
    features,avail,dates,symbols = data[0],data[4],pd.DatetimeIndex(data[6]),pd.Index(data[7])
    universe = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id
    rows = []
    for day,frame in source.groupby("date"):
        basket = pick_targets(frame,*SPEC)
        long = [s for (side,s) in basket if side==1]
        short = [s for (side,s) in basket if side==-1]
        assert len(long)==20 and len(short)<=10 and not set(long)&set(short)
        names = long+short
        pos = symbols.get_indexer(names)
        t = dates.get_loc(day)
        assert (pos>=0).all() and avail[t,pos].all()
        window = features[t-cfg["lookback"]+1:t+1]
        z = model.encode(torch.from_numpy(window[:,pos].transpose(1,0,2)[None]))[0].numpy()
        x = np.r_[z[:20].mean(0),z[20:].mean(0) if short else np.zeros(z.shape[1]),len(short)/10]
        frame = frame.set_index("symbol")
        lv = frame.loc[long]
        sv = frame.loc[short]
        lf = lv.long_entry.to_numpy(bool)
        sf = sv.short_entry.to_numpy(bool)
        valid = lv.loc[lf,"long_r"].notna().all() and sv.loc[sf,"short_r"].notna().all()
        mature = pd.concat([lv.loc[lf,"label_available_at"],sv.loc[sf,"label_available_at"]])
        valid = bool(valid and mature.notna().all() and len(mature)>0)
        L = float(lv.loc[lf,"long_r"].sum()/20) if valid else np.nan
        S = float(-sv.loc[sf,"short_r"].sum()/10) if valid else np.nan
        rows.append(dict(date=day,decision_at=frame.decision_at.iloc[0],mature_at=mature.max() if valid else pd.NaT,
                         L=L,S=S,spread=L-S,x=x,short_n=len(short),basket=basket))
    return pd.DataFrame(rows),universe


class TwoHeads(nn.Module):
    def __init__(self, input_dim, width, family, leg_scales, common_scale):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(input_dim,width),nn.GELU(),
                                                  nn.Linear(width,1)) for _ in range(2)])
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.family = family
        self.register_buffer("leg_scales",torch.tensor(leg_scales,dtype=torch.float32))
        self.common_scale = common_scale

    def leg_values(self,x):
        outputs=torch.cat([head(x) for head in self.heads],dim=1)
        if self.family=="binary":
            outputs=torch.tanh(outputs/2)
        return outputs*self.leg_scales

    def forward(self,x):
        values=self.leg_values(x)
        return (values[:,0:1]-values[:,1:2])/self.common_scale


def fit(train,cutoff,losses, *, widths=(16,64), families=("mean","binary"), batch_reference_width=None):
    assert train.mature_at.lt(cutoff).all() and len(train)>=40
    scaler = StandardScaler().fit(np.stack(train.x))
    x = torch.tensor(scaler.transform(np.stack(train.x)),dtype=torch.float32)
    y = train[["L","S"]].to_numpy()
    scale = max(float(np.sqrt(np.mean(train.spread.to_numpy()**2))),1e-6)
    leg_scales = np.maximum(np.sqrt(np.mean(y*y,axis=0)),1e-6)
    models = {}
    for width in widths:
        for family in families:
            torch.manual_seed(42)
            model = TwoHeads(x.shape[1],width,family,leg_scales,scale)
            if batch_reference_width is not None and width != batch_reference_width:
                # Match the reference width's shuffle after its initialization.
                torch.manual_seed(42)
                TwoHeads(x.shape[1],batch_reference_width,family,leg_scales,scale)
            opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            target = torch.tensor(y/leg_scales if family=="mean" else np.where(y>0,1.,-1.),dtype=torch.float32)
            for epoch in range(1,13):
                for idx in torch.randperm(len(x)).split(64):
                    output = torch.cat([head(x[idx]) for head in model.heads],dim=1)
                    loss = ((output-target[idx])**2).mean() if family=="mean" else F.softplus(-target[idx]*output).mean()
                    assert torch.isfinite(loss)
                    opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    output = torch.cat([head(x) for head in model.heads],dim=1)
                    error = ((output-target)**2).mean(dim=0) if family=="mean" else F.softplus(-target*output).mean(dim=0)
                    if family=="mean":
                        error=error*torch.tensor(leg_scales**2,dtype=torch.float32)
                losses.append(dict(cutoff=cutoff,width=width,family=family,epoch=epoch,weeks=len(train),loss_L=float(error[0]),loss_S=float(error[1])))
            model.eval()
            models[f"{family}{width}"] = model
    return scaler,scale,models


def main(out):
    val,hist = [STANDARD/"snapshots"/p for p in ("validation","history")]
    manifests = [snapshot(p) for p in (val,hist)]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,("validation","test"))]
    r = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    paths = [Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_ = score_members([(*paths,r)],*manifests,TAPE,proxies[0][2])
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    ind = pd.read_parquet(ROOT/"outputs/industry_mlp_width64_v1/report/forecasts.parquet")
    ewma = pd.read_parquet(RISK,columns=["date","symbol","ewma"]).set_index(["date","symbol"]).ewma
    archive = pd.read_parquet(ROOT/"outputs/group_fox_v1/report/weekly.parquet")
    all_stats,all_weeks,all_pairs,all_years,all_pred,losses = [],[],[],[],[],[]
    train,final = None,None
    for phase,directory,(frame,schedule,_) in zip(("validation","test"),(val,hist),proxies):
        days = pd.DatetimeIndex(schedule.date)
        assert len(days)==(153 if phase=="validation" else 297)
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        rows,universe = make_rows(directory,paths[0],cfg,source)
        if phase=="validation":
            train = rows.dropna(subset=["spread","mature_at"])
        fitted_at,current = -13,None
        settings = {"baseline":{}, "industry":{}}
        settings.update({f"{k}_T{t}{suffix}":{} for k in ("mean16","mean64","binary16","binary64")
                         for t in TEMPS for suffix in ("","_industry")})
        for i,row in rows.iterrows():
            mature = train.loc[train.mature_at.lt(row.decision_at)]
            if i-fitted_at>=13 and (phase=="validation" or current is None) and len(mature)>=40:
                current = fit(mature,row.decision_at,losses)
                fitted_at=i
                print(f"{phase} fit {row.date.date()} {len(mature)} weeks",flush=True)
            predictions = {k:np.nan for k in ("mean16","mean64","binary16","binary64")}
            leg_predictions = {k+"_"+leg:np.nan for k in predictions for leg in ("L","S")}
            probabilities = {k+"_"+leg+"_p":np.nan for k in ("binary16","binary64") for leg in ("L","S")}
            if current:
                scaler,scale,models = current
                x = torch.tensor(scaler.transform(row.x[None]),dtype=torch.float32)
                with torch.no_grad():
                    for k,model in models.items():
                        legs=model.leg_values(x).squeeze(0).numpy()
                        leg_predictions[k+"_L"],leg_predictions[k+"_S"]=legs
                        predictions[k] = float(legs[0]-legs[1])
                        if k.startswith("binary"):
                            for leg,head in zip(("L","S"),model.heads):
                                probabilities[k+"_"+leg+"_p"]=float(torch.sigmoid(head(x)).item())
            all_pred.append(dict(phase=phase,date=row.date,L=row.L,S=row.S,spread=row.spread,
                                 short_n=row.short_n,**predictions,**leg_predictions,**probabilities))
            for key in settings:
                if key in ("baseline","industry"):
                    share=.5
                else:
                    signal,rest = key.split("_T")
                    temp = float(rest.replace("_industry",""))
                    p = .5 if not np.isfinite(predictions[signal]) else float(torch.sigmoid(torch.tensor(predictions[signal]/temp)))
                    share=.5+.25*(p-.5)
                settings[key][row.date]=share
        if phase=="test": final=current
        industry = ind.loc[ind.phase.eq(phase)].set_index(["date","group"]).mlp
        books = {}
        for fee,borrow in ((10,.0835),(30,.12)):
            for arm,shares in settings.items():
                apply_industry = arm=="industry" or arm.endswith("_industry")
                def modify(day,basket):
                    if not apply_industry: return basket
                    longs = {k:w for k,w in basket.items() if k[0]==1}
                    names = [k[1] for k in longs]
                    groups = universe.loc[names]
                    n=groups.value_counts().sort_index()
                    budget=shares[day]
                    q0=n/20
                    risk=ewma.loc[day].reindex(names).groupby(groups).agg(lambda a:a.mean(skipna=False))
                    anchor=tilt(q0,-np.log(risk.where(risk.gt(0))),1.)
                    signal=industry.loc[day].reindex(q0.index)
                    q=tilt(anchor,signal,.02)
                    delta=q-q0
                    q=q0+delta*min(1.,.05/max(delta.abs().max(),1e-12))
                    return {k:(budget*q[groups[k[1]]]/n[groups[k[1]]] if k[0]==1 else w)
                            for k,w in basket.items()}
                book,events = replay(source,days,SPEC,cost_bps=fee,borrow_ann=borrow,
                                     long_share_by_date=shares,reweight=modify)
                keys = events[["date","symbol","side"]].assign(filled=events.filled.gt(0))
                if arm=="baseline":
                    basekeys=keys
                    old=archive.query("phase==@phase and portfolio=='research_B0_F0_s42_a1' and book=='LS50' and trade_bps==@fee and borrow_annual==@borrow and missing_penalty==0 and coverage_scope=='full_calendar'")
                    np.testing.assert_allclose(book.net,old.set_index("date").loc[days].net,atol=1e-12,rtol=0)
                else: pd.testing.assert_frame_equal(keys,basekeys)
                case=dict(phase=phase,trade_bps=fee,borrow=borrow,arm=arm)
                books[arm]=book
                all_stats.append(dict(**case,**metrics(book)))
                all_weeks.append(book.assign(**case))
                for year,g in book.groupby(book.date.dt.year):
                    all_years.append(dict(**case,year=year,weeks=len(g),mean_bps=g.net.mean()*1e4,
                                          cumulative=(1+g.net).prod()-1))
            for arm,book in books.items():
                controls=["baseline"] if arm!="baseline" else []
                if arm.endswith("_industry"):
                    controls += [arm.removesuffix("_industry"),"industry"]
                for control in controls:
                    all_pairs.append(dict(phase=phase,trade_bps=fee,arm=arm,control=control,
                                          **paired(book.net.to_numpy(),books[control].net.to_numpy())))
            for family in ("mean","binary"):
                for temp in TEMPS:
                    a,b=f"{family}16_T{temp}",f"{family}64_T{temp}"
                    all_pairs.append(dict(phase=phase,trade_bps=fee,arm=b,control=a,
                                          **paired(books[b].net.to_numpy(),books[a].net.to_numpy())))
            for width in (16,64):
                for temp in TEMPS:
                    a,b=f"mean{width}_T{temp}",f"binary{width}_T{temp}"
                    all_pairs.append(dict(phase=phase,trade_bps=fee,arm=b,control=a,
                                          **paired(books[b].net.to_numpy(),books[a].net.to_numpy())))
        print(f"{phase} done {len(days)} weeks",flush=True)
    assert final is not None
    def save(stage):
        for name,value in (("metrics",all_stats),("paired",all_pairs),("yearly",all_years),
                           ("predictions",all_pred),("training_loss",losses)):
            pd.DataFrame(value).to_csv(stage/f"{name}.csv",index=False)
        pd.concat(all_weeks).to_parquet(stage/"weekly.parquet",index=False)
        scaler,scale,models=final
        torch.save(dict(states={k:m.state_dict() for k,m in models.items()},scale=scale,
                        mean=torch.tensor(scaler.mean_),std=torch.tensor(scaler.scale_)),stage/"heads.pt")
    publish(out,save)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("out",type=Path); args=p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4): main(args.out.resolve())
