"""Scan the two BCE allocation levels, then replay the locked validation choice."""
import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_old_longshort_softmax_temperature import ARCHIVE, COSTS, SIGNALS, legacy_inputs


def grid_replay(data, baskets, indices, long_shares, fee, borrow):
    last_raw = last_unit = last_names = None
    last_net = np.zeros(long_shares.shape[1])
    weekly = []
    sizes = np.array([40,10])
    for t, p in zip(indices,long_shares):
        units = np.column_stack([p,1-p])/sizes
        side_turn = []
        gross = np.zeros(len(p))
        raws = []
        for k, (names, sign) in enumerate(zip(baskets[t],(1,-1))):
            assert len(names)==sizes[k] and len(np.unique(names))==sizes[k]
            known = data["valid"][t,names] & np.isfinite(data["y"][t,names])
            raw = np.where(known,np.expm1(data["y"][t,names]),0.)
            raws.append(raw)
            unit = units[:,k]
            gross += sign*unit*raw.sum(dtype=float)
            if last_names is None:
                side_turn.append(unit*len(names))
                continue
            _, old, _ = np.intersect1d(last_names[k],names,assume_unique=True,return_indices=True)
            old_weights = last_unit[:,k,None]*(1+last_raw[k])/(1+last_net[:,None])
            left = np.ones(len(last_names[k]),dtype=bool)
            left[old] = False
            overlap = np.abs(unit[:,None]-old_weights[:,old]).sum(axis=1)
            side_turn.append(overlap+unit*(len(names)-len(old))+old_weights[:,left].sum(axis=1))
        last_net = gross-(side_turn[0]+side_turn[1])*fee/1e4-(1-p)*borrow/52
        assert (last_net>-1).all()
        weekly.append(last_net)
        last_raw,last_names,last_unit = raws,baskets[t],units
    return np.array(weekly)


def load_phase(split, dates):
    signals = pd.read_parquet(SIGNALS,filters=[("split","=",split)])
    indices = dates.get_indexer(signals.date)
    assert len(indices)==(133 if split=="val" else 283) and (indices>=0).all() and np.all(np.diff(indices)>0)
    assert np.isfinite(signals.freeze_projection).all()
    return indices,signals.freeze_projection.gt(0).to_numpy()


def sweep(out, data, dates, baskets, *, tail_floor=False):
    indices,positive = load_phase("val",dates)
    grid = np.array(list(combinations_with_replacement(range(101),2)))
    levels = grid/100
    shares = levels[:,positive.astype(int)].T
    books = [grid_replay(data,baskets,indices,shares,fee,borrow) for fee,borrow in COSTS]
    means = np.column_stack([a.mean(axis=0)*1e4 for a in books])
    count = int(np.ceil(.1*len(indices)))
    tails = np.column_stack([np.partition(a,count-1,axis=0)[:count].mean(axis=0)*1e4 for a in books])
    baseline = int(np.flatnonzero((grid==[40,70]).all(axis=1))[0])
    feasible = (tails>=tails[baseline]-1e-8).all(axis=1) if tail_floor else np.ones(len(grid),dtype=bool)
    assert feasible[baseline]
    objective = means.mean(axis=1)
    options = np.flatnonzero(feasible & (objective[feasible].max()-objective<=1e-8))
    winner = min(options,key=lambda i:(np.abs(grid[i]-[40,70]).sum(),*grid[i]))
    probes = [winner,*[int(np.flatnonzero((grid==key).all(axis=1))[0])
                       for key in ([40,70],[0,100],[100,100],[0,0])]]
    for f,(fee,borrow) in enumerate(COSTS):
        for i in probes:
            share = np.where(positive,levels[i,1],levels[i,0])
            exact = replay(data,dates,baskets,indices,share,"check",cost_bps=fee,borrow_ann=borrow)
            np.testing.assert_allclose(books[f][:,i],exact.net,atol=1e-10,rtol=0)
            assert np.isclose(tails[i,f],tail_mean(exact.net.to_numpy())*1e4,atol=1e-8,rtol=0)
    low,high = map(int,grid[winner])
    mean = float(np.where(positive,high,low).mean())
    lock = dict(low_long_pct=low,high_long_pct=high,validation_mean_long_pct=mean,
                validation_mean_short_pct=100-mean,validation_weeks=len(indices),positive_weeks=int(positive.sum()),
                validation_10_bps=float(means[winner,0]),validation_30_bps=float(means[winner,1]),
                validation_objective=float(objective[winner]),tail_constrained=tail_floor,
                feasible_grid_points=int(feasible.sum()),validation_tail_10_bps=float(tails[winner,0]),
                validation_tail_30_bps=float(tails[winner,1]),baseline_tail_10_bps=float(tails[baseline,0]),
                baseline_tail_30_bps=float(tails[baseline,1]))

    def save(stage):
        pd.DataFrame(dict(low_long_pct=grid[:,0],high_long_pct=grid[:,1],
                          net_10_bps=means[:,0],net_30_bps=means[:,1],objective=objective,
                          tail_10_bps=tails[:,0],tail_30_bps=tails[:,1],feasible=feasible)).to_csv(
            stage/"grid.csv",index=False)
        (stage/"selection.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8")
    publish(out/"selection",save)
    print(json.dumps(lock),flush=True)


def compare(out, data, dates, baskets):
    lock = json.loads((out/"selection/selection.json").read_text(encoding="utf-8"))
    low,high = lock["low_long_pct"]/100,lock["high_long_pct"]/100
    assert 0<=low<=high<=1
    variants = {"step_wide":(.4,.7),"selected":(low,high)}
    if lock.get("tail_constrained"):
        prior = json.loads((out.parent/"old_longshort_band_grid_v1/selection/selection.json").read_text(encoding="utf-8"))
        variants["unrestricted"] = prior["low_long_pct"]/100,prior["high_long_pct"]/100
        static = prior["validation_mean_long_pct"]/100
        variants["fixed_unrestricted_val_mean"] = static,static
    table,diffs,weekly = [],[],[]
    for split in ("val","test"):
        indices,positive = load_phase(split,dates)
        archive = pd.read_parquet(ARCHIVE,filters=[("split","=",split),("arm","=","step_wide")])
        for fee,borrow in COSTS:
            books = {}
            for arm,levels in variants.items():
                w = np.where(positive,levels[1],levels[0])
                book = replay(data,dates,baskets,indices,w,arm,cost_bps=fee,borrow_ann=borrow,attribution=True)
                np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                if arm=="step_wide":
                    old = archive.loc[archive.trade_bps.eq(fee)].reset_index(drop=True)
                    cols = ["date","net","turnover","long_net","short_net"]
                    pd.testing.assert_frame_equal(book[cols],old[cols],check_exact=True)
                elif arm=="selected" and split=="val":
                    assert np.isclose(book.net.mean()*1e4,lock[f"validation_{fee}_bps"],atol=1e-8,rtol=0)
                    if lock.get("tail_constrained"):
                        assert tail_mean(book.net.to_numpy())>=tail_mean(books["step_wide"].net.to_numpy())-1e-12
                books[arm] = book
                case = dict(split=split,trade_bps=fee,arm=arm)
                weekly.append(book.assign(**case))
                table.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                  long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                  mean_long_share=w.mean()))
            for arm,book in books.items():
                if arm!="step_wide":
                    diffs.append(dict(split=split,trade_bps=fee,arm=arm,**paired(
                        book.net.to_numpy(),books["step_wide"].net.to_numpy())))

    def save(stage):
        book = pd.concat(weekly,ignore_index=True)
        assert len(book)==416*2*len(variants) and not book.duplicated(["split","date","trade_bps","arm"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(table).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
    publish(out/"report",save)
    print("locked replay verified",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("stage",choices=("validation","history"))
    parser.add_argument("--tail-floor",action="store_true")
    args = parser.parse_args()
    data,dates,baskets,*_ = legacy_inputs()
    if args.stage=="validation":
        sweep(args.out.resolve(),data,dates,baskets,tail_floor=args.tail_floor)
    else:
        compare(args.out.resolve(),data,dates,baskets)
