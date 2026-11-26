"""Apply the same legacy allocation signal to locked B0 and P6 baskets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_dataset_three_year import run_book
from replay_equal_weight_model_books import locked_history
from replay_kit_risk import paired
from replay_longshort_prediction import ROOT, SPEC, metrics, publish, replay, score_pair


SIGNALS = ROOT/"outputs/old_longshort_bce_loss_v1/report/signals.parquet"


def main(out):
    frame,schedule,members = locked_history()
    signal = pd.read_parquet(SIGNALS,filters=[("split","=","test")]).set_index("date",verify_integrity=True)
    common = schedule.loc[schedule.date.isin(signal.index)].copy()
    dates = pd.DatetimeIndex(common.date)
    assert len(dates)==283 and dates.is_monotonic_increasing and dates.equals(pd.DatetimeIndex(signal.index))
    z = signal.loc[dates,"freeze_projection"]
    assert np.isfinite(z).all()
    positive = z.gt(0)
    policies = {"fixed50":pd.Series(.5,index=dates),
                "wide":pd.Series(np.where(positive,.7,.4),index=dates),
                "full_switch":positive.astype(float)}
    years = (common.exit_at.iloc[-1]-common.entry_at.iloc[0]).total_seconds()/86400/365.2425
    assert years>0
    stats,comparisons,weekly = [],[],[]
    for lock,scores in members.values():
        model = lock["arm"]
        source = score_pair(frame,scores["test"]["long"],scores["test"]["short"],schedule)
        for fee,borrow in ((10,.0835),(30,.12)):
            books = {}
            for arm,shares in policies.items():
                book,events = replay(source,dates,SPEC,cost_bps=fee,borrow_ann=borrow,long_share_by_date=shares)
                flags = events[["date","symbol","side"]]
                if arm=="fixed50":
                    base_flags = flags
                    base_fill = events.filled.gt(0)
                    old,_ = run_book(source,common,SPEC,fee,borrow)
                    np.testing.assert_array_equal(book.net,old.net)
                else:
                    pd.testing.assert_frame_equal(flags,base_flags)
                    np.testing.assert_array_equal(events.filled.gt(0),base_fill & events.desired.gt(0))
                np.testing.assert_allclose(book.net,book.gross_ret-book.trading_cost-book.borrow_cost,
                                           atol=1e-12,rtol=0)
                case = dict(model=model,trade_bps=fee,borrow_ann=borrow,arm=arm)
                stats.append(dict(**case,**metrics(book),annual_calendar=float(np.expm1(np.log1p(book.net).sum()/years)),
                                  mean_long_target=float(shares.mean())))
                weekly.append(book.assign(**case,signal=z.to_numpy(),target_long=shares.to_numpy()))
                books[arm] = book
                if arm!="fixed50":
                    comparisons.append(dict(**case,control="fixed50",**paired(
                        book.net.to_numpy(),books["fixed50"].net.to_numpy())))
        print(f"{model}: 283 matched weeks, three policies checked at both fee levels",flush=True)

    def save(stage):
        book = pd.concat(weekly,ignore_index=True)
        assert len(book)==283*2*2*3 and not book.duplicated(["date","model","trade_bps","arm"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(stats).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(comparisons).to_csv(stage/"paired.csv",index=False)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
