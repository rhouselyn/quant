"""Registered OO / NO / NN head-refit comparisons on the original execution ledger."""
import shutil

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_p6_head_refit as run
import p6_head_refit_bce as bce


def report():
    run.backend('BASE')
    import replay_linear_seed_ensemble as linear
    import weekly_policy_study as study
    import rank_risk_parent as parent
    from run_cross_rank_expert import save
    from audit_weekly_event_batch import audit
    out=run.OUT/'report';out.mkdir(exist_ok=True);linear.OUT=out
    policies=('BASE','BASE_NATIVE',*[f'{a}_{kind}' for a in run.ARMS for kind in ('OO','NO','NN')])
    row_count=0;tables=[];all_signals=[]
    for phase in ('validation','test'):
        old_signal=study.calendar(phase);days=old_signal.index
        inherited=pd.read_parquet(run.PARENT/f'report/{phase}_weeks.parquet')
        inherited_events=pd.read_parquet(run.PARENT/f'report/{phase}_events.parquet')
        weekly=[];events=[]
        # Parent ledgers are immutable controls, independently audited again below.
        for name in ('BASE',*run.ARMS):
            rows=inherited[inherited.arm.eq(name)].copy()
            ev=inherited_events[inherited_events.arm.eq(name)].copy()
            label='BASE' if name=='BASE' else name+'_OO'
            weekly.append(rows.assign(arm=label));events.append(ev.assign(arm=label))
        for arm in ('BASE',*run.ARMS):
            loaded=[run.execution_source(run.specs(arm)[seed],phase)[0] for seed in run.SEEDS]
            schedule=run.execution_source(run.specs(arm)[42],phase)[1]
            schedule=schedule[schedule.date.isin(days)]
            np.testing.assert_array_equal(schedule.date,days)
            heads=[run.load_heads(arm,seed,arm!='BASE') for seed in run.SEEDS]
            with threadpool_limits(limits=4):books=linear.ensemble_orders(loaded,heads,phase,arm+'_refit')
            if arm=='BASE':
                reference=run.ORIGINAL/f'orders/{phase}/P6_MUON_SQRELU_linear'
                for name in ('L20','S10'):
                    old=pd.read_parquet(reference/(name+'.parquet'))
                    old=old[old.date.isin(days)].sort_values(['date','symbol']).reset_index(drop=True)
                    new=books[name][books[name].date.isin(days)].sort_values(['date','symbol']).reset_index(drop=True)
                    for c in ('score_long','score_short'):
                        np.testing.assert_allclose(new[c],old[c],atol=1e-12,rtol=0,equal_nan=True)
            new_signal=bce.predict(arm,phase).reindex(days)
            np.testing.assert_array_equal(new_signal.isna(),old_signal.isna())
            all_signals.append(pd.DataFrame(dict(date=days,phase=phase,arm=arm,old=old_signal.to_numpy(),new=new_signal.to_numpy())))
            cases={'BASE_NATIVE':new_signal} if arm=='BASE' else {arm+'_NO':old_signal,arm+'_NN':new_signal}
            for label,signal in cases.items():
                plans={}
                for day,value in signal.items():
                    sign=1 if value>0 else -1
                    plans[day]={} if pd.isna(value) else parent.pick_targets(
                        books['L20' if sign>0 else 'S10'].query('date==@day'),20 if sign>0 else 0,
                        10 if sign<0 else 0,1. if sign>0 else 0.,1. if sign<0 else 0.)
                for fee,borrow in ((10,.0835),(30,.12)):
                    w,e=parent.replay(books['L20'],days,(20,10,0.,0.),fee,borrow,target_picker=lambda g,*_:plans[g.date.iloc[0]])
                    weekly.append(w.merge(schedule,on='date',validate='one_to_one').assign(arm=label,fee=fee))
                    if fee==10:events.append(e.assign(arm=label))
            print(phase,arm,'matching heads replayed',flush=True)
        weekly=pd.concat(weekly,ignore_index=True);events=pd.concat(events,ignore_index=True)
        assert set(weekly.arm)==set(policies) and len(weekly)==len(days)*len(policies)*2
        for fee in (10,30):
            baseline=weekly.query("arm=='BASE' and fee==@fee")
            reference=pd.read_parquet(study.REFERENCE/f'{phase}_weeks.parquet').query("arm=='top_equal' and fee==@fee")
            np.testing.assert_array_equal(baseline.date,reference.date)
            for col in ('net','gross_ret','borrow_cost','trading_cost','turnover','long_w','short_w'):
                np.testing.assert_allclose(baseline[col],reference[col],atol=1e-12,rtol=0)
        save(out/f'{phase}_weeks.parquet',lambda p:weekly.to_parquet(p,index=False))
        save(out/f'{phase}_events.parquet',lambda p:events.to_parquet(p,index=False))
        row_count+=len(weekly);rows=[]
        periods=['all','through2019'] if phase=='validation' else ['all','through2025']
        for (arm,fee),g in weekly.groupby(['arm','fee']):
            controls=['BASE']
            if arm.endswith('_NO'):controls.append(arm[:-3]+'_OO')
            if arm.endswith('_NN'):controls.extend([arm[:-3]+'_NO','BASE_NATIVE'])
            for period in [*periods,*g.date.dt.year.unique()]:
                subset=g if period=='all' else g[g.date.dt.year.le(2019 if period=='through2019' else 2025)] if isinstance(period,str) else g[g.date.dt.year.eq(period)]
                for control in dict.fromkeys(controls):
                    ref=weekly[weekly.arm.eq(control)&weekly.fee.eq(fee)].set_index('date').loc[subset.date]
                    delta=subset.net.to_numpy()-ref.net.to_numpy()
                    rows.append(dict(arm=arm,fee=fee,period=str(period),control=control,weeks=len(subset),
                        **parent.independently_calculated(subset),**parent.paired(subset.net.to_numpy(),ref.net.to_numpy()),
                        ex_best3_bps=np.sort(delta)[:-3].mean()*1e4))
        table=pd.DataFrame(rows);tables.append(table)
        save(out/f'{phase}_metrics.csv',lambda p:table.to_csv(p,index=False))
        if phase=='validation':
            indexed=table.query("control=='BASE'").set_index(['period','arm','fee']);eligible=[]
            for arm in (f'{a}_NN' for a in run.ARMS):
                a,base=indexed.loc[('all',arm)],indexed.loc[('all','BASE')]
                if (a.cagr.gt(base.cagr).all() and a.max_drawdown.lt(base.max_drawdown).all()
                    and indexed.loc[('through2019',arm)].mean_delta_bps.gt(0).all()
                    and indexed.loc[('2020',arm)].mean_delta_bps.gt(0).all()):eligible.append(arm)
            chosen=max(eligible,key=lambda a:(indexed.loc[('all',a)].cagr-indexed.loc[('all','BASE')].cagr).min()) if eligible else 'BASE'
            run.write(out/'selection.json',dict(selected=chosen,eligible=eligible,metrics=run.sha(out/'validation_metrics.csv')))
    pd.concat(all_signals,ignore_index=True).to_csv(out/'signals.csv',index=False)
    gates={};indexed=tables[-1].query("control=='BASE'").set_index(['period','arm','fee'])
    for arm in (f'{a}_NN' for a in run.ARMS):
        a,base=indexed.loc[('all',arm)],indexed.loc[('all','BASE')]
        gates[arm]=bool(a.cagr.gt(base.cagr).all() and a.max_drawdown.lt(base.max_drawdown).all()
                       and indexed.loc[('through2025',arm)].cagr.gt(indexed.loc[('through2025','BASE')].cagr).all())
    files={p.name:run.sha(p) for p in out.iterdir() if p.suffix in ('.csv','.parquet')}
    run.write(out/'complete.json',dict(status='complete',rows=row_count,files=files,historical_gates=gates,
        locks=run.sha(run.OUT/'all_validation_locks.json'),policies=list(policies),prefixes=40,reranker_heads=40,bce_heads=12))
    shutil.copy2(run.OUT/'input_manifest.json',out/'manifest.json')
    run.write(out/'audit.json',audit(out))
