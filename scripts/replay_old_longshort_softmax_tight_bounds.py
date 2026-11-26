"""Lock three validation drawdown floors on the existing softmax bounds grid."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_old_longshort_softmax_bounds import COSTS, ROOT, TEMP, legacy_inputs, phase, softmax_share


PARENT = ROOT/"outputs/old_longshort_softmax_bounds_v1/report"
BASES = {"full_switch":None,"softmax_40_70":(.4,.7),"softmax_0_97":(0.,.97)}


def main(out):
    grid = pd.read_csv(PARENT/"validation_grid.csv")
    assert len(grid)==2601 and not grid.duplicated(["low_long_pct","high_long_pct"]).any()
    val_archive = pd.read_parquet(PARENT/"weekly.parquet",filters=[("split","=","val")])
    baseline = np.array([metrics(val_archive.query("arm=='full_switch' and trade_bps==@fee"))["max_drawdown"]
                         for fee,_ in COSTS])
    improvement = (baseline-grid[["drawdown_10","drawdown_30"]].to_numpy()).min(axis=1)
    grid["distance"] = (grid.low_long_pct-40).abs()+(grid.high_long_pct-70).abs()
    locks = {}
    for points in (2,3,5):
        feasible = grid.loc[improvement>=points/100]
        assert len(feasible)>0
        tied = feasible.loc[feasible.objective.ge(feasible.objective.max()-1e-8)]
        row = tied.sort_values(["distance","low_long_pct","high_long_pct"]).iloc[0]
        locks[f"reduction_{points}"] = dict(low=int(row.low_long_pct),high=int(row.high_long_pct),
                                           feasible=len(feasible),mean_10=row.mean_10_bps,mean_30=row.mean_30_bps,
                                           dd_10=row.drawdown_10,dd_30=row.drawdown_30)
    data,dates,baskets,*_ = legacy_inputs()
    ref_names = {"full_switch":"full_switch","softmax_40_70":"softmax_40_70","softmax_0_97":"selected"}
    policy = BASES|{arm:(row["low"]/100,row["high"]/100) for arm,row in locks.items()}

    def save(stage):
        (stage/"selection.json").write_text(json.dumps(locks,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(locks),flush=True)
        report,diffs,weeks = [],[],[]
        for split in ("val","test"):
            ix,z = phase(split,dates)
            prob = expit(z/TEMP)
            archive = val_archive if split=="val" else pd.read_parquet(PARENT/"weekly.parquet",
                                                                       filters=[("split","=","test")])
            for fee,borrow in COSTS:
                books = {}
                for arm,band in policy.items():
                    w = (z>0).astype(float) if band is None else softmax_share(prob,*band)
                    book = replay(data,dates,baskets,ix,w,arm,cost_bps=fee,borrow_ann=borrow,attribution=True)
                    np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                    stats = metrics(book)
                    if arm in BASES:
                        ref = ref_names[arm]
                        cols = ["date","net","long_net","short_net","turnover"]
                        old = archive.query("trade_bps==@fee and arm==@ref").reset_index(drop=True)
                        pd.testing.assert_frame_equal(book[cols],old[cols],check_exact=True)
                    elif split=="val":
                        np.testing.assert_allclose([stats["mean_bps"],stats["max_drawdown"]],
                                                   [locks[arm][f"mean_{fee}"],locks[arm][f"dd_{fee}"]],
                                                   atol=1e-8,rtol=0)
                    case = dict(split=split,trade_bps=fee,arm=arm)
                    report.append(dict(**case,**stats,tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                       long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                       mean_long_share=w.mean()))
                    weeks.append(book.assign(**case))
                    books[arm] = book
                for arm in locks:
                    for control in BASES:
                        diffs.append(dict(split=split,trade_bps=fee,arm=arm,control=control,
                                          **paired(books[arm].net.to_numpy(),books[control].net.to_numpy())))
        week = pd.concat(weeks,ignore_index=True)
        assert len(week)==416*2*len(policy) and not week.duplicated(["split","date","trade_bps","arm"]).any()
        week.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(report).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        print("all three locked ranges and baseline ledgers verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
