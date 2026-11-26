"""Choose the wide-band sigmoid temperature on validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_old_longshort_bce_rules import PARENT, ROOT, legacy_inputs, softmax_share


TEMPERATURES = (.005,.01,.02,.05,.1,.2,.5,1.)
LOWER_TEMPERATURES = tuple(map(float,np.geomspace(1e-6,.005,121)))
COSTS = ((10,.08),(30,.12))
SIGNALS = PARENT/"signals.parquet"
ARCHIVE = ROOT/"outputs/old_longshort_bce_rules_v1/report/weekly.parquet"
FULL_ARCHIVE = ROOT/"outputs/old_longshort_full_cost_v1/report/weekly.parquet"


def evaluate(split, temperatures, data, dates, baskets, *, full_range=False):
    signals = pd.read_parquet(SIGNALS,filters=[("split","=",split)])
    archive = pd.read_parquet(FULL_ARCHIVE if full_range else ARCHIVE,filters=[("split","=",split)])
    indices = dates.get_indexer(signals.date)
    assert len(indices)==(133 if split=="val" else 283) and (indices>=0).all() and np.all(np.diff(indices)>0)
    z = signals.freeze_projection.to_numpy(dtype=float)
    baseline = "full_switch" if full_range else "step_wide"
    weights = {baseline:np.where(z>0,1.,0.) if full_range else np.where(z>0,.7,.4)}
    for temp in temperatures:
        probability = expit(z/temp)
        weights[f"softmax_{temp:g}"] = probability if full_range else softmax_share(probability,.4,.7)
    low,high = (0.,1.) if full_range else (.4,.7)
    summary, comparisons, weeks = [], [], []
    for fee,borrow in COSTS:
        books = {}
        for arm,w in weights.items():
            assert np.isfinite(w).all() and ((w>=low)&(w<=high)).all()
            book = replay(data,dates,baskets,indices,w,arm,cost_bps=fee,borrow_ann=borrow,attribution=True)
            np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
            if arm==baseline or (not full_range and arm=="softmax_1"):
                prior = arm if arm==baseline else "softmax_wide"
                old = archive.query("trade_bps==@fee and arm==@prior").reset_index(drop=True)
                cols = ["date","net","turnover","long_net","short_net"]
                pd.testing.assert_frame_equal(book[cols],old[cols],check_exact=True)
            books[arm] = book
            case = dict(split=split,trade_bps=fee,arm=arm)
            weeks.append(book.assign(**case,logit=z))
            summary.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                mean_long_share=w.mean(),long_sd=w.std()))
            if arm!=baseline:
                comparisons.append(dict(**case,control=baseline,
                                        **paired(book.net.to_numpy(),books[baseline].net.to_numpy())))
    return summary,comparisons,weeks


def main(out, temperatures=TEMPERATURES, include_zero=False):
    data,dates,baskets,*_ = legacy_inputs()

    def save(stage):
        val,val_pairs,val_weeks = evaluate("val",temperatures,data,dates,baskets)
        results = pd.DataFrame(val).groupby("arm").mean_bps.mean()
        means = {temp:float(results[f"softmax_{temp:g}"]) for temp in temperatures}
        if include_zero:
            means[0.] = float(results["step_wide"])
        best = max(temp for temp,value in means.items() if max(means.values())-value<=1e-8)
        lock = dict(chosen_temperature=best,validation_metric="mean_net_bps_average_of_10_and_30",
                    validation_scores=means)
        (stage/"selection.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8")
        print(f"validation selected and locked T={best:g}",flush=True)
        selected = (best,) if best>0 else ()
        hist,hist_pairs,hist_weeks = evaluate("test",selected,data,dates,baskets)
        pd.DataFrame(val+hist).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(val_pairs+hist_pairs).to_csv(stage/"paired.csv",index=False)
        weekly = pd.concat(val_weeks+hist_weeks,ignore_index=True)
        expected = 133*2*(1+len(temperatures))+283*2*(1+len(selected))
        assert len(weekly)==expected and not weekly.duplicated(["split","date","trade_bps","arm"]).any()
        weekly.to_parquet(stage/"weekly.parquet",index=False)
        print("historical replay verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--lower-grid",action="store_true")
    args = parser.parse_args()
    if args.lower_grid:
        main(args.out.resolve(),LOWER_TEMPERATURES,include_zero=True)
    else:
        main(args.out.resolve())
