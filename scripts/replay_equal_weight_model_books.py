"""Audit and replay fixed 50/50 model books at matched stock counts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_dataset_three_year import run_book
from replay_longshort_prediction import CATALOG, ROOT, STANDARD, TAPE, metrics, phase_proxy, publish, score_members, score_pair, snapshot
from replay_old_longshort_bce_loss import legacy_inputs


def locked_history():
    records = json.loads(CATALOG.read_text(encoding="utf-8"))["members"]
    specs = [(*[Path(row[k]) for k in ("run","validation_scores","lock","test_scores")],row)
             for row in records if row["arm"] in ("B0","P6")]
    val,hist = [STANDARD/"snapshots"/p for p in ("validation","history")]
    vm,hm = snapshot(val),snapshot(hist)
    _,_,vdigest = phase_proxy(val,vm,TAPE,TAPE.with_name("eligibility.parquet"),phase="validation")
    frame,schedule,_ = phase_proxy(hist,hm,TAPE,TAPE.with_name("eligibility.parquet"),phase="test")
    members,_ = score_members(specs,vm,hm,TAPE,vdigest)
    assert len(members)==2 and len(schedule)==297
    return frame,schedule,members


def main(out):
    frame,schedule,members = locked_history()
    archive = pd.read_parquet(ROOT/"outputs/group_fox_v1/report/weekly.parquet")
    legacy = pd.read_parquet(ROOT/"outputs/old_longshort_bce_loss_v1/report/signals.parquet",
                             filters=[("split","=","test")])
    common = schedule.loc[schedule.date.isin(legacy.date)]
    data,dates,*_ = legacy_inputs()
    rows = []
    for day in common.date:
        i = dates.get_loc(day)
        rows.append(pd.DataFrame(dict(date=day,symbol=data["symbols"],score=data["score"][i])))
    old_scores = pd.concat(rows,ignore_index=True)
    sources = {lock["arm"]:score_pair(frame,scores["test"]["long"],scores["test"]["short"],schedule)
               for lock,scores in members.values()}
    portfolios = {lock["arm"]:name for name,(lock,_) in members.items()}
    old_source = score_pair(frame.loc[frame.date.isin(common.date)],old_scores,old_scores,common)
    print(f"loaded locked scores: {len(schedule)} native weeks, {len(common)} matched weeks",flush=True)

    table,weekly = [],[]
    for model,source in (sources|{"old_scores":old_source}).items():
        cases = [("common",40,common)]
        if model!="old_scores":
            cases += [("full",20,schedule),("full",40,schedule)]
        for scope,n,dateset in cases:
            for fee,borrow in ((10,.0835),(30,.12)):
                trade,events = run_book(source,dateset,(n,10,.5,.5),fee,borrow)
                if scope=="full" and n==20 and fee==10:
                    portfolio = portfolios[model]
                    ref = archive.query("phase=='test' and portfolio==@portfolio and book=='LS50' and trade_bps==@fee "
                                        "and borrow_annual==@borrow and missing_penalty==0 and coverage_scope=='full_calendar'")
                    np.testing.assert_array_equal(trade.date,ref.date)
                    np.testing.assert_allclose(trade.net,ref.net,rtol=0,atol=1e-12)
                start,end = trade.entry_at.iloc[0],trade.exit_at.iloc[-1]
                years = (end-start).total_seconds()/86400/365.2425
                case = dict(model=model,scope=scope,long_slots=n,short_slots=10,trade_bps=fee,borrow_ann=borrow)
                assert (trade.long_w<=.5+1e-12).all() and (trade.short_w<=.5+1e-12).all()
                intended_long = events.loc[events.side.eq(1)].groupby("date").size().reindex(trade.date,fill_value=0)
                stat = metrics(trade.drop(columns=["entry_at","exit_at"]) if scope=="common" else trade)
                table.append(dict(**case,**stat,annual_calendar=float(np.expm1(np.log1p(trade.net).sum()/years)),
                                  start=start,end=end,average_long_names=intended_long.mean(),
                                  average_short_names=trade.intended_short_n.mean()))
                weekly.append(trade.assign(**case))

    def save(stage):
        pd.DataFrame(table).to_csv(stage/"metrics.csv",index=False)
        book = pd.concat(weekly,ignore_index=True)
        assert not book.duplicated(["model","scope","long_slots","trade_bps","date"]).any()
        book.to_parquet(stage/"weekly.parquet",index=False)
    publish(out,save)
    print("fixed 50/50 replays verified",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
