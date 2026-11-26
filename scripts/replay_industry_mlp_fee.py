"""Replay the frozen MLP16 and MLP64 forecasts with explicit turnover costs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from replay_industry_joint_risk import (
    CATALOG, ROOT, SPEC, STANDARD, TAPE, load_source, metrics, optimize, paired,
    phase_proxy, pick_targets, publish, replay, risk_bridge, score_members, score_pair, snapshot,
)


def main(out, loss="original"):
    val,hist=[STANDARD/"snapshots"/p for p in ("validation","history")]
    phases=("validation","test")
    manifests=[snapshot(d) for d in (val,hist)]
    proxies=[phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
             for d,m,p in zip((val,hist),manifests,phases)]
    record=next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec=[Path(record[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_=score_members([(*spec,record)],*manifests,TAPE,proxies[0][2])
    lock,scores=next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3]
    attention=pd.read_parquet(ROOT/"outputs/industry_joint_risk_v1/report/weekly.parquet")
    dirs={width:ROOT/"outputs"/name/"report" for width,name in [(16,"industry_mlp_v1"),(64,"industry_mlp_width64_v1")]}
    old_signal="mlp"
    if loss!="original":
        dirs={width:ROOT/"outputs"/name/"report" for width,name in
              [(16,"industry_mlp_joint_v1"),(64,"industry_mlp_width64_joint_v1")]}
        old_signal=loss
    soft={width:pd.read_parquet(p/"weekly.parquet") for width,p in dirs.items()}
    forecast={width:pd.read_parquet(p/"forecasts.parquet").set_index(["date","group"])[old_signal]
              for width,p in dirs.items()}
    pd.testing.assert_index_equal(forecast[16].index,forecast[64].index)
    pd.testing.assert_series_equal(forecast[16].notna(),forecast[64].notna())
    daily,calendar,symbols,_=load_source()
    close=daily.pivot(index="date",columns="symbol",values="close").reindex(index=calendar,columns=symbols)
    opening=daily.pivot(index="date",columns="symbol",values="open").reindex_like(close)
    daily_returns=np.log(close).diff()
    del daily
    universe=pd.read_csv(hist/"universe.csv").set_index("symbol").loc[symbols,"industry_id"]
    sessions=pd.read_parquet(hist/"sessions.parquet").set_index("date")
    observed=pd.read_parquet(hist/"weekly.parquet",columns=["date","symbol","observed"])
    observed=observed.loc[observed.observed].groupby("date").symbol.agg(set)
    table,diffs,weekly=[],[],[]
    for phase,(frame,schedule,_) in zip(phases,proxies):
        dates=pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        source=score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        inputs,active={},[]
        for day,g in source.groupby("date"):
            names=[s for _,s in pick_targets(g,*SPEC)]
            assert len(names)==20
            stock_groups=universe.loc[names].to_numpy()
            sector=np.unique(stock_groups)
            cols=pd.Index(symbols).get_indexer(names)
            inside=stock_groups[:,None]==sector
            q0=inside.sum(0)/20
            U=inside/inside.sum(0)
            stock=np.zeros((len(symbols),len(sector)))
            stock[cols]=U
            present=universe.index.isin(observed.loc[day])
            B=(universe.to_numpy()[:,None]==sector)&present[:,None]
            B=B/B.sum(0)
            session=sessions.loc[day]
            i,j,k=calendar.get_indexer([session.last_session,session.entry_date,session.exit_date])
            assert 60<=i<j<k and calendar[i]<=day
            hist_returns=daily_returns.iloc[i-59:i+1].fillna(0.).to_numpy()*np.sqrt(k-j)
            V,_=risk_bridge(hist_returns,B,stock,np.eye(len(sector)))
            values={width:f.loc[day].reindex(sector).to_numpy() for width,f in forecast.items()}
            available=np.isfinite(values[16])
            assert available.all() or not available.any()
            if available.all():
                active.append(day)
            inputs[day]=(names,U,q0,V,i,j,g.set_index("symbol").long_entry.reindex(names).to_numpy(bool),
                         values,bool(available.all()))
        assert len(active)==(104 if phase=="validation" else 297)
        active=pd.DatetimeIndex(active)
        for fee in (10,30):
            books={}
            for arm in ("b0","risk_fee","attn_fee","mlp16_soft","mlp64_soft","mlp16_free","mlp64_free","mlp16_fee","mlp64_fee"):
                width=64 if "64" in arm else 16
                prior_holding=None
                def targets(g,*_):
                    nonlocal prior_holding
                    day=g.date.iloc[0]
                    names,U,q0,V,i,j,filled,values,available=inputs[day]
                    prior=np.zeros(len(names))
                    if prior_holding is not None:
                        entry,old_names,old_weights=prior_holding
                        assert entry<=i
                        relatives=(close.iloc[i][old_names]/opening.iloc[entry][old_names]).replace([np.inf,-np.inf],np.nan).fillna(1.)
                        marked=old_weights*relatives.to_numpy()
                        nav=1+np.sum(marked-old_weights)
                        assert nav>0
                        prior=pd.Series(marked/nav,index=old_names).reindex(names,fill_value=0.).to_numpy()
                    a=values[width] if available and arm!="risk_fee" else np.zeros(len(q0))
                    q=optimize(q0,U,prior,a,V,0 if available and arm.endswith("_free") else fee)
                    w=U@q
                    if abs(w.sum()-1)>5e-13:
                        w=w/w.sum()
                    prior_holding=(j,names,w*filled)
                    return {(1,s):v for s,v in zip(names,w)}
                if arm=="risk_fee" or arm.endswith(("_free","_fee")) and arm!="attn_fee":
                    book,_=replay(source,dates,SPEC,cost_bps=fee,target_picker=targets)
                    if arm=="risk_fee":
                        reference=attention.query("phase==@phase and trade_bps==@fee and arm=='risk_fee'")
                        np.testing.assert_allclose(book.net,reference.net,atol=1e-9,rtol=0)
                else:
                    old_arm={"attn_fee":"static_fee","b0":"b0"}.get(arm,old_signal)
                    archive=soft[width] if arm.endswith("_soft") else attention
                    book=archive.query("phase==@phase and trade_bps==@fee and arm==@old_arm").copy()
                assert pd.DatetimeIndex(book.date).equals(dates)
                case=dict(phase=phase,trade_bps=fee,arm=arm)
                weekly.append(book.assign(**case))
                books[arm]=book.set_index("date")
                controls=[] if arm=="b0" else ["b0"]
                if arm in ("mlp16_fee","mlp64_fee"):
                    controls+=["risk_fee","attn_fee",f"mlp{width}_soft",f"mlp{width}_free"]
                if arm=="mlp64_fee":
                    controls+=["mlp16_fee"]
                for scope,days in [("all",dates),("active",active)]:
                    selected=books[arm].loc[days]
                    table.append(dict(**case,scope=scope,**metrics(selected.reset_index())))
                    for ctrl in controls:
                        diffs.append(dict(**case,scope=scope,control=ctrl,
                                          **paired(selected.net.to_numpy(),books[ctrl].loc[days].net.to_numpy())))
            print(f"{phase} {fee} bp: {len(dates)} weeks, {len(active)} MLP signal weeks",flush=True)

    def save(stage):
        pd.DataFrame(table).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        pd.concat(weekly,ignore_index=True).to_parquet(stage/"weekly.parquet",index=False)
    publish(out,save)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--loss",choices=("original","mse","joint"),default="original")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.out.resolve(),args.loss)
