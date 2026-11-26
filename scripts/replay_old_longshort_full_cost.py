"""Compare endpoint and continuous cost-aware allocation with full switching."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_longshort_cost import check_solver
from replay_old_longshort_bce_rules import PARENT, QUOTES, ROOT, legacy_inputs, planned_shares
from replay_old_longshort_softmax_temperature import COSTS


THRESHOLDS = (0.,.0025,.005,.01,.02,.04,.08)


def band(z, threshold):
    return np.where(np.abs(z)<threshold,np.where(z>0,.7,.4),np.where(z>0,1.,0.))


def main(out):
    check_solver()
    data,dates,baskets,gaps,complete,train = legacy_inputs()
    assert len(train)==473 and complete[train].all()
    scale = pd.read_csv(ROOT/"outputs/old_longshort_bce_rules_v1/report/signal_scale.csv").iloc[0]
    up,down = scale.positive_net_gap,scale.nonpositive_net_gap
    np.testing.assert_allclose([up,down],[gaps[train][gaps[train]>0].mean(),gaps[train][gaps[train]<=0].mean()],
                               atol=1e-12,rtol=0)
    quotes = pd.read_parquet(QUOTES,columns=["date","symbol","open","close"])
    opening,close = [quotes.pivot(index="date",columns="symbol",values=k).reindex(
        index=dates,columns=data["symbols"]).to_numpy() for k in ("open","close")]
    archive_file = ROOT/"outputs/old_longshort_band_grid_v1/report/weekly.parquet"

    def save(stage):
        table,diffs,weeks,threshold_results = [],[],[],[]
        choice = None
        for split in ("val","test"):
            signals = pd.read_parquet(PARENT/"signals.parquet",filters=[("split","=",split)])
            archive = pd.read_parquet(archive_file,filters=[("split","=",split)])
            ix = dates.get_indexer(signals.date)
            assert len(ix)==(133 if split=="val" else 283) and (ix>=0).all() and np.all(np.diff(ix)>0)
            z = signals.freeze_projection.to_numpy(dtype=float)
            assert np.isfinite(z).all()
            prob = expit(z)
            estimated_gap = prob*up+(1-prob)*down-.08/52
            for fee,borrow in COSTS:
                kwargs = dict(cost_bps=fee,borrow_ann=borrow,attribution=True)
                w = {"full_switch":band(z,0.),"step_wide":np.where(z>0,.7,.4)}
                for binary,rule in ((True,"endpoint"),(False,"continuous")):
                    w[f"fee_{rule}"] = planned_shares(data,baskets,ix,estimated_gap,opening,close,
                                                       fee,borrow,0.,1.,endpoints=binary)
                    w[f"free_{rule}"] = planned_shares(data,baskets,ix,estimated_gap,opening,close,
                                                        0,0,0.,1.,endpoints=binary)
                    if binary:
                        assert np.isin(w[f"fee_{rule}"],[0.,1.]).all()
                if split=="val":
                    for threshold in THRESHOLDS:
                        book = replay(data,dates,baskets,ix,band(z,threshold),"weak_signal",**kwargs)
                        row = metrics(book)
                        threshold_results.append(dict(threshold=threshold,trade_bps=fee,mean_bps=row["mean_bps"],
                                                      max_drawdown=row["max_drawdown"]))
                elif choice>0:
                    w["weak_signal_locked"] = band(z,choice)
                books = {}
                for arm,weights in w.items():
                    book = replay(data,dates,baskets,ix,weights,arm,**kwargs)
                    np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                    if arm in ("full_switch","step_wide"):
                        old_arm = "selected" if arm=="full_switch" else arm
                        expected = archive.query("trade_bps==@fee and arm==@old_arm").reset_index(drop=True)
                        cols = ["date","net","turnover","long_net","short_net"]
                        pd.testing.assert_frame_equal(book[cols],expected[cols],check_exact=True)
                    books[arm] = book
                    case = dict(split=split,trade_bps=fee,arm=arm)
                    table.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                      long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                      mean_long_share=weights.mean(),
                                      full_long_weeks=int((weights==1).sum()),full_short_weeks=int((weights==0).sum())))
                    weeks.append(book.assign(**case,logit=z,gross_gap=estimated_gap))
                for arm,book in books.items():
                    if arm=="full_switch":
                        continue
                    refs = ["full_switch"]
                    if arm.startswith("fee_"):
                        refs.append(arm.replace("fee_","free_",1))
                    for ref in refs:
                        diffs.append(dict(split=split,trade_bps=fee,arm=arm,control=ref,
                                          **paired(book.net.to_numpy(),books[ref].net.to_numpy())))
            if split=="val":
                sweep = pd.DataFrame(threshold_results)
                baseline = sweep.query("threshold==0").set_index("trade_bps")
                mean_change = sweep.mean_bps-sweep.trade_bps.map(baseline.mean_bps)
                dd_change = sweep.max_drawdown-sweep.trade_bps.map(baseline.max_drawdown)
                sweep["passes_fee"] = (mean_change>=-1e-8)&(dd_change<=1e-12)
                feasible = sweep.groupby("threshold").passes_fee.all()
                choice = float(sweep.groupby("threshold").max_drawdown.mean()[feasible].idxmin())
                sweep.to_csv(stage/"weak_signal_validation.csv",index=False)
                (stage/"selection.json").write_text(json.dumps(dict(threshold=choice),indent=2)+"\n",encoding="utf-8")
                print(f"validation locked weak-signal threshold {choice:g}",flush=True)
        book = pd.concat(weeks,ignore_index=True)
        assert len(book)==416*2*6+(283*2 if choice>0 else 0)
        assert not book.duplicated(["split","date","trade_bps","arm"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(table).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        print("both fee levels and original ledgers verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
