"""Select the allocation bounds of the frozen BCE softmax."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_old_longshort_band_grid import grid_replay
from replay_old_longshort_bce_rules import softmax_share
from replay_old_longshort_softmax_temperature import COSTS, FULL_ARCHIVE, ROOT, SIGNALS, legacy_inputs


TEMP = .005
OLD_SOFT = ROOT/"outputs/old_longshort_softmax_temperature_v1/report/weekly.parquet"


def phase(split, dates):
    signal = pd.read_parquet(SIGNALS,filters=[("split","=",split)])
    indices = dates.get_indexer(signal.date)
    assert len(indices)==(133 if split=="val" else 283) and (indices>=0).all() and (np.diff(indices)>0).all()
    z = signal.freeze_projection.to_numpy(dtype=float)
    assert np.isfinite(z).all()
    return indices,z


def drawdown(r):
    wealth = np.vstack([np.ones(r.shape[1]),np.cumprod(1+r,axis=0)])
    return np.max(1-wealth/np.maximum.accumulate(wealth,axis=0),axis=0)


def main(out):
    data,dates,baskets,*_ = legacy_inputs()

    def save(stage):
        indices,z = phase("val",dates)
        grid = np.array(list(product(range(51),range(50,101))))
        weights = softmax_share(expit(z[:,None]/TEMP),grid[:,0]/100,grid[:,1]/100)
        assert ((weights>=grid[:,0]/100-1e-12)&(weights<=grid[:,1]/100+1e-12)).all()
        full = (z>0).astype(float)
        weekly_grid = [grid_replay(data,baskets,indices,weights,fee,borrow) for fee,borrow in COSTS]
        means = np.column_stack([r.mean(axis=0)*1e4 for r in weekly_grid])
        dd = np.column_stack([drawdown(r) for r in weekly_grid])
        full_dd = np.array([metrics(replay(data,dates,baskets,indices,full,"full",cost_bps=fee,
                                           borrow_ann=borrow))["max_drawdown"] for fee,borrow in COSTS])
        feasible = (full_dd-dd>=.01).all(axis=1)
        assert feasible.any()
        objective = means.mean(axis=1)
        tied = np.flatnonzero(feasible&(objective>=objective[feasible].max()-1e-8))
        winner = min(tied,key=lambda i:(np.abs(grid[i]-[40,70]).sum(),*grid[i]))
        low,high = map(int,grid[winner])
        for f,(fee,borrow) in enumerate(COSTS):
            for i in (winner,*[int(np.flatnonzero((grid==pair).all(axis=1))[0]) for pair in ([40,70],[0,100],[50,50])]):
                witness = replay(data,dates,baskets,indices,weights[:,i],"witness",cost_bps=fee,borrow_ann=borrow)
                np.testing.assert_allclose(witness.net,weekly_grid[f][:,i],atol=1e-10,rtol=0)
                assert np.isclose(metrics(witness)["max_drawdown"],dd[i,f],atol=1e-10,rtol=0)
        lock = dict(low_long_pct=low,high_long_pct=high,temperature=TEMP,feasible_points=int(feasible.sum()),
                    validation_gross=1.,validation_mean_long=float(weights[:,winner].mean()),
                    validation_mean_net_bps=objective[winner])
        (stage/"selection.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8")
        pd.DataFrame(dict(low_long_pct=grid[:,0],high_long_pct=grid[:,1],mean_10_bps=means[:,0],
                          mean_30_bps=means[:,1],drawdown_10=dd[:,0],drawdown_30=dd[:,1],
                          objective=objective,feasible=feasible)).to_csv(stage/"validation_grid.csv",index=False)
        print(json.dumps(lock),flush=True)
        rows,diffs,books_out = [],[],[]
        for split in ("val","test"):
            ix,logits = phase(split,dates)
            books_by_arm = {
                "full_switch":pd.read_parquet(FULL_ARCHIVE,filters=[("split","=",split),("arm","=","full_switch")]),
                "softmax_40_70":pd.read_parquet(OLD_SOFT,filters=[("split","=",split),("arm","=","softmax_0.005")]),
            }
            prob = expit(logits/TEMP)
            schedules = {"full_switch":(logits>0).astype(float),
                         "softmax_40_70":softmax_share(prob,.4,.7),
                         "selected":softmax_share(prob,low/100,high/100)}
            for fee,borrow in COSTS:
                books = {}
                for arm,w in schedules.items():
                    book = replay(data,dates,baskets,ix,w,arm,cost_bps=fee,borrow_ann=borrow,attribution=True)
                    np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                    if arm in books_by_arm:
                        archived = books_by_arm[arm].loc[lambda a:a.trade_bps.eq(fee)].reset_index(drop=True)
                        cols = ["date","net","turnover","long_net","short_net"]
                        pd.testing.assert_frame_equal(book[cols],archived[cols],check_exact=True)
                    case = dict(split=split,trade_bps=fee,arm=arm)
                    books[arm] = book
                    books_out.append(book.assign(**case))
                    rows.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                     long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                     mean_long_share=w.mean()))
                for control in ("full_switch","softmax_40_70"):
                    diffs.append(dict(split=split,trade_bps=fee,control=control,
                                      **paired(books["selected"].net.to_numpy(),books[control].net.to_numpy())))
        pd.DataFrame(rows).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        weekly = pd.concat(books_out,ignore_index=True)
        assert len(weekly)==416*2*3 and not weekly.duplicated(["split","date","trade_bps","arm"]).any()
        weekly.to_parquet(stage/"weekly.parquet",index=False)
        print("locked historical replay verified",flush=True)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
