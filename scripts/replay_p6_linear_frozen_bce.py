"""Fixed old BCE direction applied to completed five-seed stock rank ensembles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from complementary_books_data import evaluation_frame
from eval_weekly_architecture import replay,pick_targets
from report_rolling_anchor_seeds import checked_stats,paired
from run_p4_muon_seeds import ROOT,sha,write,read,immutable,TAPE

OUT=ROOT/'outputs/p6_linear_frozen_bce_v1'
SIGNAL=ROOT/'outputs/bce_final_audit_v1/complete_calendar_signals.csv'
PROTOCOL=ROOT/'docs/research_20261123_p6_linear_frozen_bce_protocol.md'
LINEAR=ROOT/'outputs/linear_seed_ensemble_v1'
ANCHOR=ROOT/'outputs/anchor_linear_seeds_v1'


def cases():
    result={}
    for tag,kind in [('B0_direct','direct'),('B0_linear','linear')]:
        result[tag]=dict(folder=LINEAR/f'orders/test/{kind}',archive=LINEAR/'report/weekly.parquet',rank=False)
    parent=ROOT/'outputs/p6_muon_linear_seeds_v1'
    for kind in ('direct','linear'):
        tag='P6_MUON_SQRELU_'+kind
        result[tag]=dict(folder=parent/'orders/test'/tag,archive=parent/'report/weekly.parquet',rank=False)
    return result


def baskets(spec,schedule):
    if spec['rank']:
        raw=pd.read_parquet(spec['folder']/'ranks.parquet');raw.date=pd.to_datetime(raw.date)
        out={}
        for book in ('L20','S10','LS50'):
            long_n=20 if book=='LS50' else 0
            result={}
            for day in schedule.date:
                f=raw.loc[raw.date.eq(day)]
                long=f.loc[f.side.eq('long')].sort_values(['mean_rank','symbol']).symbol.head(20)
                short=f.loc[f.side.eq('short')&f.long_n.eq(long_n)].sort_values(['mean_rank','symbol']).symbol.head(10)
                result[day]=(tuple(long) if book!='S10' else (),tuple(short) if book!='L20' else ())
            out[book]=result
        return out
    out={}
    for book,budget in [('L20',(20,0,1.,0.)),('S10',(0,10,0.,1.)),('LS50',(20,10,.5,.5))]:
        raw=pd.read_parquet(spec['folder']/f'{book}.parquet');raw.date=pd.to_datetime(raw.date)
        result={}
        for day,f in raw.loc[raw.date.isin(schedule.date)].groupby('date'):
            target=pick_targets(f,*budget)
            result[day]=(tuple(s for sign,s in target if sign==1),tuple(s for sign,s in target if sign==-1))
        assert set(result)==set(schedule.date);out[book]=result
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    specs=cases();paths=[Path(__file__),PROTOCOL,SIGNAL,TAPE,TAPE.with_name('eligibility.parquet')]
    for spec in specs.values():paths += [spec['archive'],*([spec['folder']/'ranks.parquet'] if spec['rank'] else [spec['folder']/f'{b}.parquet' for b in ('L20','S10','LS50')])]
    import sys
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and Path(file).is_file() and Path(file).suffix=='.py' and Path(file).resolve().is_relative_to(ROOT):paths.append(Path(file).resolve())
    directory=ROOT/'outputs/dataset_v2/standard_v1/snapshots/history'
    for file in directory.rglob('*'):
        if file.is_file():paths.append(file)
    old_manifest=read(ROOT/'outputs/ensemble_frozen_bce_v1/input_manifest.json')
    for file in (SIGNAL,TAPE,TAPE.with_name('eligibility.parquet')):assert sha(file)==old_manifest['files'][str(file)],file
    paths.append(ROOT/'outputs/ensemble_frozen_bce_v1/weekly.parquet')
    immutable(OUT/'input_manifest.json' ,dict(files={str(p):sha(p) for p in set(paths)}))
    _,frame,schedule=evaluation_frame('test');assert len(schedule)==295
    signals=pd.read_csv(SIGNAL,parse_dates=['date']).set_index('date').reindex(schedule.date)
    assert signals.fixed_5.notna().all();shares=dict(zip(schedule.date,signals.fixed_5.gt(0).astype(float)))
    weeks=[]
    for arm,spec in specs.items():
        books=baskets(spec,schedule);archive=pd.read_parquet(spec['archive'])
        for mode in ('fixed50','frozen_bce'):
            weight=dict.fromkeys(schedule.date,.5) if mode=='fixed50' else shares
            chosen=books['LS50'] if mode=='fixed50' else {d:(books['L20'][d][0],books['S10'][d][1]) for d in schedule.date}
            def picker(rows,ln,sn,lw,sw):
                long,short=chosen[rows.date.iloc[0]]
                return {(side,s):w/n for side,n,names,w in [(1,20,long,lw),(-1,10,short,sw)] if w>0 for s in names}
            for fee,borrow in ((10,.0835),(30,.12)):
                w,_=replay(frame,schedule.date,(20,10,.5,.5),fee,borrow,long_share_by_date=weight,target_picker=picker)
                w=w.rename(columns={'close_fallback':'exit_blocked_or_absent'}).merge(schedule,on='date',validate='one_to_one')
                if mode=='fixed50':
                    ref=archive.loc[archive.arm.eq(arm)&archive.seed.eq(-1)&archive.phase.eq('test')&archive.book.eq('LS50')&archive.trade_bps.eq(fee)&archive.date.isin(schedule.date)].sort_values('date')
                    np.testing.assert_array_equal(w.date,ref.date)
                    for c in ('net','gross_ret','turnover','trading_cost','borrow_cost'):np.testing.assert_allclose(w[c],ref[c],rtol=0,atol=1e-12)
                weeks.append(w.assign(arm=arm,mode=mode,trade_bps=fee,borrow_annual=borrow))
        print('replayed frozen BCE',arm,flush=True)
    weekly=pd.concat(weeks,ignore_index=True);assert len(weekly)==4720
    old=pd.read_parquet(ROOT/'outputs/ensemble_frozen_bce_v1/weekly.parquet')
    for arm,oldarm in [('B0_direct','B0_direct'),('B0_linear','B0_linear'),('P6_MUON_SQRELU_direct','P6_MUON_SQRELU')]:
        keys=['mode','trade_bps','date']
        actual=weekly.loc[weekly.arm.eq(arm)].sort_values(keys).reset_index(drop=True)
        ref=old.loc[old.arm.eq(oldarm)].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[keys],ref[keys])
        for col in ('net','gross_ret','turnover','trading_cost','borrow_cost'):np.testing.assert_allclose(actual[col],ref[col],rtol=0,atol=1e-12)
    metrics=[];annual=[]
    for key,w in weekly.groupby(['arm','mode','trade_bps','borrow_annual']):
        case=dict(zip(['arm','mode','trade_bps','borrow_annual'],key));metrics.append(dict(**case,**checked_stats(w)))
        for year,g in w.groupby(w.date.dt.year):annual.append(dict(**case,year=int(year),**checked_stats(g)))
    metrics=pd.DataFrame(metrics);annual=pd.DataFrame(annual);assert len(metrics)==16 and len(annual)==96;comparisons=[]
    for fee in (10,30):
        panel=weekly.loc[weekly.trade_bps.eq(fee)].pivot(index='date',columns=['arm','mode'],values='net')
        for arm in specs:
            for mode,control in [('fixed50',arm),('frozen_bce','B0_direct'),('frozen_bce','B0_linear'),('frozen_bce','P6_MUON_SQRELU_direct')]:
                comparisons.append(dict(arm=arm,trade_bps=fee,control=control+'_'+mode,
                    **paired(panel[arm,'frozen_bce'].to_numpy(),panel[control,mode].to_numpy())))
    weekly.to_parquet(OUT/'weekly.parquet',index=False);metrics.to_csv(OUT/'metrics.csv',index=False);annual.to_csv(OUT/'yearly.csv',index=False);pd.DataFrame(comparisons).to_csv(OUT/'paired.csv',index=False)
    for p,h in read(OUT/'input_manifest.json')['files'].items():assert sha(p)==h,p
    write(OUT/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics_rows=len(metrics),annual_rows=len(annual),files={str(p):sha(p) for p in [OUT/'weekly.parquet',OUT/'metrics.csv',OUT/'yearly.csv',OUT/'paired.csv']}))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
