"""Replay B0 Top40 with a hindsight Top10 industry filter in its Top100 pool."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from replay_industry_oracle import OUT, STANDARD, TAPE, metrics, paired, phase_proxy, publish, replay, snapshot
from replay_kit_risk import tail_mean


SPEC = (40, 0, 1., 0.)
PARENT = OUT/"industry_freeze10_v1/report"


def main(out):
    candidates = pd.read_parquet(PARENT/"candidates.parquet").query("side=='long'")
    forecast = pd.read_parquet(PARENT/"forecasts.parquet").query("side=='long'")
    tables, diffs, weeks, orders = [], [], [], []
    for phase, name in (("validation", "validation"), ("test", "history")):
        directory = STANDARD/"snapshots"/name
        frame, schedule, _ = phase_proxy(directory, snapshot(directory), TAPE,
                                         TAPE.with_name("eligibility.parquet"), phase=phase)
        phase_candidates = candidates.loc[candidates.phase.eq(phase)]
        frame = frame.merge(phase_candidates[["date","symbol","group","rank"]],
                            on=["date","symbol"], validate="one_to_one")
        assert len(frame)==len(phase_candidates)==len(schedule)*100 and not frame.group.isna().any()
        scores = forecast.loc[forecast.phase.eq(phase)].set_index(["date","group"])
        targets = {arm: {} for arm in ("b0", "oracle", "freeze10", "matched")}
        for day, block in frame.groupby("date"):
            pool = block.sort_values("rank")
            assert pool["rank"].tolist()==list(range(1,101))
            actual = pool.long_r.fillna(0.).groupby(pool.group).mean()
            assert len(actual)>=10
            gold = actual.sort_index().sort_values(ascending=False, kind="stable").head(10).index
            model = scores.loc[day].freeze10.dropna().sort_index().sort_values(ascending=False, kind="stable")
            truth = scores.loc[day].relative_return.dropna()
            np.testing.assert_allclose(truth, (actual-pool.long_r.fillna(0.).mean()).reindex(truth.index),
                                       atol=1e-12, rtol=0)
            picks = pool.loc[pool.group.isin(gold)].symbol.head(40)
            lists = dict(b0=pool.symbol.head(40), oracle=picks,
                         freeze10=pool.loc[pool.group.isin(model.head(10).index)].symbol.head(40)
                         if len(model) else pool.symbol.head(40),
                         matched=pool.symbol.head(len(picks)))
            for arm, names in lists.items():
                targets[arm][day] = {(1,s): 1/40 for s in names}
            orders.append(dict(phase=phase,date=day,industries=gold.to_list(),oracle_symbols=picks.to_list(),
                               candidate_groups=len(actual),missing_marks=int(pool.long_r.isna().sum()),
                               oracle_count=len(picks),model_count=len(lists["freeze10"])))
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        for fee in (10,30):
            books = {}
            for arm, selections in targets.items():
                book, _ = replay(frame, dates, SPEC, cost_bps=fee,
                                 target_picker=lambda g,*_: selections[g.date.iloc[0]])
                assert (book.short_w==0).all() and (book.borrow_cost==0).all()
                np.testing.assert_allclose(book.net,book.gross_ret-book.trading_cost,atol=1e-12,rtol=0)
                book = book.merge(schedule[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
                books[arm] = book
                case = dict(phase=phase,arm=arm,trade_bps=fee)
                weeks.append(book.assign(**case))
                tables.append(dict(**case,**metrics(book),gross_bps=book.gross_ret.mean()*1e4,
                                   tail10_bps=tail_mean(book.net.to_numpy())*1e4,
                                   target_names=book.intended_n.mean(),filled_names=book.filled_n.mean(),
                                   full_target_weeks=int(book.intended_n.eq(40).sum())))
            np.testing.assert_array_equal(books["oracle"].intended_n,books["matched"].intended_n)
            for ref in ("b0","matched","freeze10"):
                diffs.append(dict(phase=phase,trade_bps=fee,control=ref,
                                  **paired(books["oracle"].net.to_numpy(),books[ref].net.to_numpy())))
        print(f"{phase}: {len(dates)} weeks, 4 arms at both cost levels",flush=True)

    def save(stage):
        book = pd.concat(weeks,ignore_index=True)
        assert len(book)==3600 and not book.duplicated(["phase","date","arm","trade_bps"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(orders).to_parquet(stage/"orders.parquet",index=False)
        pd.DataFrame(tables).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
