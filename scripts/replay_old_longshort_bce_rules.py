"""Compare allocation rules on the original frozen BCE signal and baskets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from attention_followup import replay
from eval_dataset_experiments import metrics, publish
from replay_kit_risk import paired, tail_mean
from replay_longshort_cost import check_solver, objective, optimal_share
from replay_longshort_prediction import ROOT
from replay_old_longshort_bce_loss import legacy_inputs


PARENT = ROOT/"outputs/old_longshort_bce_loss_v1/report"
QUOTES = ROOT/"data/sw_580_observed_features_2000_fri_path30/weekly.parquet"
BANDS = (("narrow",.45,.55),("wide",.4,.7))


def softmax_share(prob, low, high):
    delta = 2*(prob-.5)
    return .5 + delta*np.where(delta>=0,high-.5,.5-low)


def planned_shares(data, baskets, indices, signal, opening, close, fee, borrow, low, high, *, endpoints=False):
    shares, last = [], None
    previous_ids = np.empty(0,dtype=int)
    previous_weights = np.empty(0)
    sides = np.r_[np.ones(40),-np.ones(10)]
    units = np.r_[np.full(40,1/40),np.full(10,1/10)]
    keys_side = np.r_[np.ones(40,dtype=int),-np.ones(10,dtype=int)]
    base = np.where(sides<0,units,0.)
    for t, gap in zip(indices,signal):
        ids = np.concatenate(baskets[t])
        assert len(ids)==50 and len(np.unique(ids))==50
        keys = keys_side*(ids+1)
        if last is not None and fee>0:
            assert last<t
            if last+2<=t:
                past = data["y"][last,previous_ids]
                relative = np.where(data["valid"][last,previous_ids]&np.isfinite(past),np.exp(past),1.)
            else:
                assert last+1==t
                with np.errstate(divide="ignore",invalid="ignore"):
                    relative = close[t,previous_ids]/opening[last+1,previous_ids]
                # shortcut: flat marks for unavailable quotes, upgrade with a complete execution tape.
                relative = np.where(np.isfinite(relative)&(relative>0),relative,1.)
            marked = previous_weights*relative
            nav = 1.+sides@(marked-previous_weights)
            assert nav>0
            prior = pd.Series(marked/nav,index=previous_keys).reindex(keys,fill_value=0.).to_numpy()
        else:
            prior = np.zeros(len(keys))
        if endpoints:
            choices = np.array([low,high])
            p = choices[np.argmin(objective(choices,gap,base-prior,sides*units,fee/1e4,borrow/52))]
        else:
            p = optimal_share(gap,base-prior,sides*units,fee/1e4,borrow/52,low=low,high=high)
        assert low<=p<=high
        shares.append(p)
        previous_ids, previous_keys = ids,keys
        previous_weights = units*np.where(sides>0,p,1-p)
        last = t
    return np.array(shares)


def main(out):
    check_solver()
    grid = np.linspace(.4,.7,3001)
    base, slope = np.array([-.48,.48]),np.array([1.,-1.])
    p = optimal_share(.01,base,slope,.003,.12/52,low=.4,high=.7)
    assert objective(p,.01,base,slope,.003,.12/52)<=objective(grid,.01,base,slope,.003,.12/52).min()+1e-12
    for _,low,high in BANDS:
        np.testing.assert_allclose(softmax_share(np.array([0.,.5,1.]),low,high),[low,.5,high])
    data,dates,baskets,gaps,complete,train = legacy_inputs()
    assert len(train)==473 and complete[train].all()
    signals = pd.read_parquet(PARENT/"signals.parquet")
    archive = pd.read_parquet(PARENT/"weekly.parquet")
    assert signals.date.is_unique and len(signals)==416
    indices = dates.get_indexer(signals.date)
    assert (indices>=0).all()
    np.testing.assert_array_equal(signals.gap,gaps[indices])
    np.testing.assert_array_equal(signals.label_valid,complete[indices])
    quotes = pd.read_parquet(QUOTES,columns=["date","symbol","open","close"])
    opening,close = [quotes.pivot(index="date",columns="symbol",values=k).reindex(
        index=dates,columns=data["symbols"]).to_numpy() for k in ("open","close")]
    assert np.isfinite(close[indices]).any() and np.isfinite(opening[indices]).any()
    prior_gaps = gaps[train]
    up,down = (float(prior_gaps[prior_gaps>0].mean()),float(prior_gaps[prior_gaps<=0].mean()))
    table,diffs,weekly = [],[],[]
    for split in ("val","test"):
        use = signals.split.eq(split)
        block = signals.loc[use]
        ix = indices[use]
        assert np.all(np.diff(ix)>0)
        z = block.freeze_projection.to_numpy(dtype=float)
        assert np.isfinite(z).all()
        prob = expit(z)
        gross_gap = prob*up+(1-prob)*down-.08/52
        for fee,borrow in ((10,.08),(30,.12)):
            weights = {"static55":np.full(len(ix),.55)}
            for band,low,high in BANDS:
                weights[f"step_{band}"] = np.where(z>0,high,low)
                weights[f"softmax_{band}"] = softmax_share(prob,low,high)
                weights[f"fee_{band}"] = planned_shares(data,baskets,ix,gross_gap,opening,close,fee,borrow,low,high)
                weights[f"free_{band}"] = planned_shares(data,baskets,ix,gross_gap,opening,close,0,0,low,high)
            weights.update({arm+"_mean":np.full(len(ix),w.mean()) for arm,w in weights.items() if arm!="static55"})
            books = {}
            for arm,w in weights.items():
                book = replay(data,dates,baskets,ix,w,arm,cost_bps=fee,borrow_ann=borrow,attribution=True)
                np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                original = {"step_narrow":"freeze_projection_narrow","step_wide":"freeze_projection_wide",
                            "static55":"static55"}.get(arm)
                if original:
                    archived = archive.query("split==@split and trade_bps==@fee and arm==@original")
                    cols = ["date","net","long_net","short_net","turnover"]
                    pd.testing.assert_frame_equal(book[cols],archived[cols].reset_index(drop=True))
                books[arm] = book
                case = dict(split=split,trade_bps=fee,arm=arm)
                weekly.append(book.assign(**case,logit=z,gross_gap=gross_gap))
                table.append(dict(**case,**metrics(book),tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                  long_bps=book.long_net.mean()*1e4,short_bps=book.short_net.mean()*1e4,
                                  mean_long_share=w.mean(),long_sd=w.std()))
            for band,_,_ in BANDS:
                for rule in ("step","softmax","fee","free"):
                    key = f"{rule}_{band}"
                    refs = ["static55",f"{key}_mean"]
                    if rule!="step":
                        refs.append(f"step_{band}")
                    if rule=="fee":
                        refs += [f"free_{band}",f"softmax_{band}"]
                    for ref in refs:
                        diffs.append(dict(split=split,trade_bps=fee,arm=key,control=ref,
                                          **paired(books[key].net.to_numpy(),books[ref].net.to_numpy())))
            print(f"{split}: replayed {len(books)} arms at {fee} bp",flush=True)

    def save(stage):
        book = pd.concat(weekly,ignore_index=True)
        assert len(book)==416*2*17 and not book.duplicated(["split","date","trade_bps","arm"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(table).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        pd.DataFrame([dict(train_weeks=len(train),positive_net_gap=up,nonpositive_net_gap=down)]).to_csv(
            stage/"signal_scale.csv",index=False)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
