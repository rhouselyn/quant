"""Locked-score Top20/30 replay using the standard weekly execution proxy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_dataset_three_year import snapshot, phase_proxy, score_members, score_pair
from eval_dataset_experiments import metrics, compare_books
import eval_weekly_architecture as replay_module

ROOT = Path(__file__).resolve().parents[1]


def buffer_picker():
    previous = set()
    def pick(frame, long_n, short_n, long_share, short_share):
        nonlocal previous
        if (long_n,short_n,long_share,short_share) != (20,0,1.,0.):
            raise ValueError('buffer is defined only for the L20 book')
        known = frame.loc[np.isfinite(frame.score_long) & np.isfinite(frame.score_short)]
        ranked = known.sort_values(['score_long','symbol'], ascending=[False,True])
        retained = ranked.head(30).loc[lambda d:d.symbol.isin(previous)].head(20)
        additions = ranked.loc[~ranked.symbol.isin(retained.symbol)].head(20-len(retained))
        chosen = pd.concat([retained,additions])
        previous = set(chosen.loc[chosen.long_entry,'symbol'])
        return {(1,s):1/20 for s in chosen.symbol}
    return pick


def main():
    val = ROOT/'outputs/dataset_v2/standard_v1/snapshots/validation'
    hist = ROOT/'outputs/dataset_v2/standard_v1/snapshots/history'
    tape = ROOT/'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'
    eligibility = ROOT/'outputs/dataset_v2/replay_inputs_full/eligibility.parquet'
    batch = ROOT/'outputs/finance_faithful_v1'
    out = ROOT/'outputs/group_fox_v1/buffer'; out.mkdir(parents=True, exist_ok=True)
    vm,hm=snapshot(val),snapshot(hist)
    vp=phase_proxy(val,vm,tape,eligibility,phase='validation')
    hp=phase_proxy(hist,hm,tape,eligibility,phase='test')
    items=json.loads((batch/'catalog.json').read_text(encoding='utf8'))['members']
    specs=[(Path(i['run']),Path(i['validation_scores']),Path(i['lock']),Path(i['test_scores']),i) for i in items]
    members,_=score_members(specs,vm,hm,tape,vp[2])
    original_pick=replay_module.pick_targets
    all_rows=[]; all_weeks=[]
    baseline=pd.read_parquet(batch/'report/weekly.parquet')
    try:
        for phase,(proxy,schedule,_) in [('validation',vp),('test',hp)]:
            assert len(schedule)==(153 if phase=='validation' else 297)
            for name,(lock,data) in members.items():
                source=score_pair(proxy,data[phase]['long'],data[phase]['short'],schedule)
                for cost,borrow,penalty in [(10,.0835,0.),(30,.12,0.),(10,.0835,.2)]:
                    replay_module.pick_targets=original_pick
                    control,_=replay_module.replay(source,pd.DatetimeIndex(schedule.date),replay_module.BOOKS['L20'],cost,borrow,penalty)
                    control=control.merge(schedule,on='date',validate='one_to_one')
                    old=baseline[(baseline.phase==phase)&(baseline.portfolio==name)&(baseline.book=='L20')&
                      (baseline.trade_bps==cost)&(baseline.borrow_annual==borrow)&(baseline.missing_penalty==penalty)&
                      (baseline.coverage_scope=='full_calendar')].sort_values('date')
                    np.testing.assert_allclose(control.net,old.net,atol=1e-12)
                    np.testing.assert_allclose(control.turnover,old.turnover,atol=1e-12)
                    replay_module.pick_targets=buffer_picker()
                    candidate,_=replay_module.replay(source,pd.DatetimeIndex(schedule.date),replay_module.BOOKS['L20'],cost,borrow,penalty)
                    candidate=candidate.merge(schedule,on='date',validate='one_to_one')
                    comp,paired=compare_books(candidate,control)
                    for label,book in [('baseline',control),('buffer30',candidate)]:
                        m=metrics(book)
                        all_rows.append(dict(phase=phase,portfolio=name,mode=label,cost=cost,borrow=borrow,
                                             penalty=penalty,**m))
                    paired=paired.assign(phase=phase,portfolio=name,cost=cost,borrow=borrow,penalty=penalty)
                    all_weeks.append(paired)
                    print(phase,name,cost,penalty,'delta mean bp',paired['diff'].mean()*1e4,flush=True)
    finally:
        replay_module.pick_targets=original_pick
    pd.DataFrame(all_rows).to_csv(out/'metrics.csv',index=False)
    pd.concat(all_weeks).to_parquet(out/'paired_weekly.parquet',index=False)
    print('buffer replay completed',flush=True)


if __name__=='__main__': main()
