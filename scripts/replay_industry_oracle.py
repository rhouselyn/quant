"""Use realized industry returns as a hindsight ranking for B0's 5x5 rules."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from replay_industry_tails import (
    BORROW, CATALOG, OUT, SPEC, STANDARD, TAPE, industry_books, leg_contributions, metrics,
    paired, phase_proxy, pick_targets, publish, replay, score_members, score_pair, snapshot,
)


def main(out):
    val,hist = [STANDARD/"snapshots"/p for p in ("validation","history")]
    phases = ("validation","test")
    manifests = [snapshot(d) for d in (val,hist)]
    proxies = [phase_proxy(d,m,TAPE,TAPE.with_name("eligibility.parquet"),phase=p)
               for d,m,p in zip((val,hist),manifests,phases)]
    r = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"]=="B0")
    spec = [Path(r[k]) for k in ("run","validation_scores","lock","test_scores")]
    members,_ = score_members([(*spec,r)],*manifests,TAPE,proxies[0][2])
    lock,scores = next(iter(members.values()))
    assert lock["long_epochs"]==[1,2,3] and lock["short_epochs"]==[6,7,8]
    archive = pd.read_parquet(OUT/"industry_tails_v1/report/weekly.parquet")
    orders = pd.read_parquet(OUT/"industry_tails_v1/report/orders.parquet").query("variant=='b0_5x5'")
    assert orders.arm.nunique()==15
    books,diffs,summary,targets_log = [],[],[],[]
    for phase,directory,(frame,schedule,_) in zip(phases,(val,hist),proxies):
        dates = pd.DatetimeIndex(schedule.date)
        assert len(dates)==(153 if phase=="validation" else 297)
        old_common = orders.loc[orders.phase.eq(phase)].groupby("date").arm.nunique()
        source = score_pair(frame,scores[phase]["long"],scores[phase]["short"],schedule)
        industry = pd.read_csv(directory/"universe.csv").set_index("symbol").industry_id
        targets,complete = {},[]
        for day,g in source.groupby("date"):
            eligible = g.loc[np.isfinite(g.score_long)&np.isfinite(g.score_short)].copy()
            assert eligible.symbol.map(industry).notna().all()
            groups = eligible.symbol.map(industry)
            active = {industry[s] for _,s in pick_targets(eligible,20,0,1.,0.)}
            raw = eligible.long_r
            grouped = raw.fillna(0.).groupby(groups).mean().reindex(sorted(active))
            missing = int((raw.isna()&groups.isin(active)).sum())
            liquid = eligible.amount.where(np.isfinite(eligible.amount)&eligible.amount.gt(0)).rank(pct=True).gt(.6)
            candidates = eligible.assign(group=groups,eligible_short=liquid&eligible.short_ok)
            targets[day],ranks = industry_books(candidates,grouped,5,5,False)
            if ranks is not None:
                long,short = ranks
                assert grouped.loc[long].min()>=grouped.loc[short].max()
                if missing==0:
                    complete.append(day)
            targets_log.append(dict(phase=phase,date=day,groups=len(active),missing_marks=missing,
                                    long_groups=None if ranks is None else ranks[0],
                                    short_groups=None if ranks is None else ranks[1]))
        subsets = {"all":dates,"previous_common":dates[dates.isin(old_common[old_common.eq(15)].index)],
                   "complete":dates[dates.isin(complete)]}
        print(phase,{k:len(v) for k,v in subsets.items()},flush=True)
        for fee in (10,30):
            baseline = None
            for arm in ("b0","oracle"):
                kwargs = {} if arm=="b0" else dict(target_picker=lambda rows,*_:targets[rows.date.iloc[0]])
                book,events = replay(source,dates,SPEC,cost_bps=fee,borrow_ann=BORROW,**kwargs)
                book = book.set_index("date")
                (lg,lt),(sg,st) = leg_contributions(book,events)
                book["long_net"] = lg-lt*fee/1e4
                book["short_net"] = sg-st*fee/1e4-book.borrow_cost
                np.testing.assert_allclose(book.long_net+book.short_net,book.net,atol=1e-12,rtol=0)
                if arm=="b0":
                    baseline = book
                    prior = archive.query("phase==@phase and variant=='b0_5x5' and trade_bps==@fee and arm=='b0'")
                    np.testing.assert_allclose(book.net,prior.set_index("date").loc[dates].net,atol=1e-12,rtol=0)
                books.append(book.assign(phase=phase,arm=arm,trade_bps=fee).reset_index())
                for name,days in subsets.items():
                    v = book.loc[days].reset_index()
                    if name=="all":
                        v = v.merge(schedule[["date","entry_at","exit_at"]],on="date",validate="one_to_one")
                    summary.append(dict(phase=phase,arm=arm,trade_bps=fee,coverage=name,**metrics(v),
                                        long_bps=v.long_net.mean()*1e4,short_bps=v.short_net.mean()*1e4))
                    if arm=="oracle":
                        diffs.append(dict(phase=phase,trade_bps=fee,coverage=name,weeks=len(days),
                                          **paired(v.net.to_numpy(),baseline.loc[days].net.to_numpy())))

    def save(stage):
        pd.DataFrame(summary).to_csv(stage/"metrics.csv",index=False)
        pd.DataFrame(diffs).to_csv(stage/"paired.csv",index=False)
        pd.concat(books,ignore_index=True).to_parquet(stage/"weekly.parquet",index=False)
        pd.DataFrame(targets_log).to_parquet(stage/"industry_ranks.parquet",index=False)
    publish(out,save)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.out.resolve())
