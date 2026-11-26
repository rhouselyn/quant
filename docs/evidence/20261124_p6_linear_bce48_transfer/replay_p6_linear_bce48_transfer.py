"""Transfer frozen48-wide BCE signals into the registered P6 linear books."""
import os,sys,json,shutil,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from replay_p6_linear_frozen_bce import cases,baskets
from complementary_books_data import evaluation_frame
from eval_weekly_architecture import replay
from report_rolling_anchor_seeds import checked_stats
from replay_kit_risk import paired
from run_bce_vector_fusion import read,write,sha
ROOT=Path.cwd();OUT=ROOT/'outputs/p6_linear_bce48_transfer_v1';PARENT=ROOT/'outputs/p6_linear_frozen_bce_v1';WIDTH=ROOT/'outputs/bce_width_only_v1';BASELINE=ROOT/'docs/evidence/20261123_combination_baseline/manifest.json'
def state(status,**kw):write(OUT/'state.json',dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**kw))
def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/p)==h,p

def split_legs(weekly,events,fee):
 groups={d:g for d,g in events.groupby('date')};previous={};rows=[]
 for r in weekly.sort_values('date').itertuples():
  g=groups[r.date];held={};returns={}
  for e in g.itertuples():
   if e.filled>0:held[(int(e.side),e.symbol)]=float(e.filled);returns[(int(e.side),e.symbol)]=float(e.asset_r) if np.isfinite(e.asset_r) else 0.
  keys=sorted(held.keys()|previous.keys());lt=sum(abs(held.get(k,0)-previous.get(k,0)) for k in keys if k[0]==1);st=sum(abs(held.get(k,0)-previous.get(k,0)) for k in keys if k[0]==-1)
  lg=sum(held[k]*returns[k] for k in sorted(held) if k[0]==1);sg=-sum(held[k]*returns[k] for k in sorted(held) if k[0]==-1);ln=lg-lt*fee/1e4;sn=sg-st*fee/1e4-r.borrow_cost
  np.testing.assert_allclose([lg+sg,lt+st,ln+sn],[r.gross_ret,r.turnover,r.net],atol=1e-12,rtol=0)
  rows.append(dict(date=r.date,long_net=ln,short_net=sn,long_gross=lg,short_gross=sg,long_trading_cost=lt*fee/1e4,short_trading_cost=st*fee/1e4));previous={k:v*(1+returns[k])/(1+r.net) for k,v in held.items()}
 return weekly.merge(pd.DataFrame(rows),on='date',validate='one_to_one')

def main():
 OUT.mkdir(exist_ok=True);(OUT/'source').mkdir(exist_ok=True);registry=read(BASELINE)
 for p,h in registry['files'].items():assert sha(ROOT/p)==h,('registered baseline changed',p)
 state('preparing');_,frame,schedule=evaluation_frame('test');assert len(schedule)==295;spec=cases()['P6_MUON_SQRELU_linear'];books=baskets(spec,schedule)
 frozen=pd.read_csv(ROOT/'outputs/bce_final_audit_v1/complete_calendar_signals.csv',parse_dates=['date']).set_index('date').loc[schedule.date];current=pd.read_csv(WIDTH/'test_logits.csv',parse_dates=['date']).set_index('date').loc[schedule.date]
 signals=pd.DataFrame(dict(registered32_fixed5=frozen.fixed_5.to_numpy(),controlled32_plain=current.W32_plain.to_numpy(),controlled32_fixed5=current.W32_fixed5.to_numpy(),width48_plain=current.W48_plain.to_numpy(),width48_fixed5=current.W48_fixed5.to_numpy()),index=pd.DatetimeIndex(schedule.date)).rename_axis('date');assert signals.shape==(295,5) and np.isfinite(signals.to_numpy()).all()
 bridge=(signals.registered32_fixed5>0)!=(signals.controlled32_fixed5>0);dates=signals.index[bridge].strftime('%Y-%m-%d').tolist();assert dates==['2023-02-24'];np.testing.assert_array_equal(frozen.unaugmented>0,current.W32_plain>0)
 roster=[]
 for book,days in books.items():
  for day,(long,short) in days.items():roster.append(dict(book=book,date=day,longs='|'.join(long),shorts='|'.join(short)))
 pd.DataFrame(roster).to_csv(OUT/'frozen_baskets.csv',index=False)
 if not (OUT/'input_manifest.json').exists():
  original=read(PARENT/'input_manifest.json');files={};drift=[]
  for p,h in original['files'].items():
   actual=sha(p)
   if actual!=h:
    assert Path(p).suffix=='.py',('parent non-source input changed',p);drift.append(dict(path=p,parent_sha256=h,actual_sha256=actual))
   files[p]=actual
  paths=[BASELINE,ROOT/'docs/combination_baseline.md',ROOT/'docs/research_20261124_p6_linear_bce48_transfer_protocol.md',WIDTH/'input_manifest.json',WIDTH/'width_selection_lock.json',WIDTH/'validation_lock.json',WIDTH/'test_logits.csv',WIDTH/'test_diagnostics.csv',PARENT/'weekly.parquet',PARENT/'metrics.csv']
  paths += [spec['folder']/f'{b}.parquet' for b in ('L20','S10','LS50')]
  paths += [Path(r['path']) for r in read(WIDTH/'validation_lock.json')['selections'] if r['width'] in (32,48)]
  paths += [ROOT/p for p in registry['files']]
  for module in list(sys.modules.values()):
   p=getattr(module,'__file__',None)
   if p and Path(p).is_file() and Path(p).suffix=='.py' and Path(p).resolve().is_relative_to(ROOT):paths.append(Path(p).resolve())
  for p in paths:files[str(p.resolve())]=sha(p)
  shutil.copyfile(Path(__file__),OUT/'source/replay_p6_linear_bce48_transfer.py');write(OUT/'input_manifest.json',dict(files=files,source={str(p.relative_to(OUT)):sha(p) for p in (OUT/'source').glob('*.py')},registered_baseline_files=len(registry['files']),parent_source_drift=drift));write(OUT/'source_drift.json',drift)
 verify();signals.to_csv(OUT/'frozen_signals.csv');selection=OUT/'signal_lock.json';payload=dict(source_width_selection_sha256=sha(WIDTH/'width_selection_lock.json'),signal_sha256=sha(OUT/'frozen_signals.csv'),baskets_sha256=sha(OUT/'frozen_baskets.csv'),width48_user_requested=True,registered_vs_controlled32_changed_dates=dates)
 if selection.exists():assert read(selection)==payload
 else:write(selection,payload)
 weekly=[];events_count=[];start=time.perf_counter()
 for arm in signals:
  for rule in ('full','wide'):
   share=dict(zip(signals.index,signals[arm].gt(0).astype(float) if rule=='full' else np.where(signals[arm]>0,.7,.4)))
   chosen={day:(books['L20'][day][0],books['S10'][day][1]) for day in schedule.date} if rule=='full' else books['LS50']
   def picker(rows,ln,sn,lw,sw):
    long,short=chosen[rows.date.iloc[0]];return {(side,s):weight/n for side,n,names,weight in [(1,20,long,lw),(-1,10,short,sw)] if weight>0 for s in names}
   for fee,borrow in ((10,.0835),(30,.12)):
    state('replaying',arm=arm,rule=rule,fee=fee,completed=len(weekly),total=20);w,events=replay(frame,schedule.date,(20,10,.5,.5),fee,borrow,long_share_by_date=share,target_picker=picker);w=split_legs(w,events,fee);w=w.rename(columns={'close_fallback':'exit_blocked_or_absent'}).merge(schedule,on='date',validate='one_to_one');w=w.assign(arm=arm,rule=rule,trade_bps=fee,borrow_annual=borrow);weekly.append(w);events_count.append(dict(arm=arm,rule=rule,fee=fee,events=len(events)))
 weekly=pd.concat(weekly,ignore_index=True);assert len(weekly)==5900 and not weekly.duplicated(['arm','rule','trade_bps','date']).any();ref=pd.read_parquet(PARENT/'weekly.parquet')
 for fee in (10,30):
  a=weekly.loc[weekly.arm.eq('registered32_fixed5')&weekly.rule.eq('full')&weekly.trade_bps.eq(fee)];b=ref.loc[ref.arm.eq('P6_MUON_SQRELU_linear')&ref['mode'].eq('frozen_bce')&ref.trade_bps.eq(fee)];q=a.merge(b,on='date',validate='one_to_one');assert len(q)==295
  for col in ('net','gross_ret','turnover','trading_cost','borrow_cost','long_w','short_w','net_exposure','missing','exit_blocked_or_absent'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
 metric=[];annual=[];cohorts=[]
 for key,w in weekly.groupby(['arm','rule','trade_bps','borrow_annual']):
  case=dict(zip(['arm','rule','trade_bps','borrow_annual'],key));stats=checked_stats(w);row=dict(**case,**stats,long_bp=float(w.long_net.mean()*1e4),short_bp=float(w.short_net.mean()*1e4));metric.append(row)
  for year,g in w.groupby(w.date.dt.year):annual.append(dict(**case,year=int(year),**checked_stats(g),long_bp=float(g.long_net.mean()*1e4),short_bp=float(g.short_net.mean()*1e4)))
  g=w.loc[w.date.dt.year.le(2025)];assert len(g)==255;cohorts.append(dict(**case,**checked_stats(g),long_bp=float(g.long_net.mean()*1e4),short_bp=float(g.short_net.mean()*1e4)))
 metrics=pd.DataFrame(metric);assert len(metrics)==20;metrics.to_csv(OUT/'metrics.csv',index=False);weekly.to_parquet(OUT/'weekly.parquet',index=False);pd.DataFrame(annual).to_csv(OUT/'yearly.csv',index=False);pd.DataFrame(cohorts).to_csv(OUT/'metrics_2021_2025.csv',index=False)
 comparisons=[];directions=[]
 for arm in signals:
  controls=['registered32_fixed5']
  if arm.startswith('width48'):controls.append('controlled32_'+('fixed5' if arm.endswith('fixed5') else 'plain'))
  for control in controls:
   if arm==control:continue
   mask=(signals[arm]>0)!=(signals[control]>0);directions.append(dict(arm=arm,control=control,changed_weeks=int(mask.sum()),changed_dates='|'.join(signals.index[mask].strftime('%Y-%m-%d'))))
   for rule in ('full','wide'):
    for fee in (10,30):
     a=weekly.loc[weekly.arm.eq(arm)&weekly.rule.eq(rule)&weekly.trade_bps.eq(fee)].sort_values('date');b=weekly.loc[weekly.arm.eq(control)&weekly.rule.eq(rule)&weekly.trade_bps.eq(fee)].sort_values('date');gross=float((a.gross_ret.to_numpy()-b.gross_ret.to_numpy()).mean()*1e4);trade=float((a.trading_cost.to_numpy()-b.trading_cost.to_numpy()).mean()*1e4);borrow=float((a.borrow_cost.to_numpy()-b.borrow_cost.to_numpy()).mean()*1e4);np.testing.assert_allclose((a.net.to_numpy()-b.net.to_numpy()).mean()*1e4,gross-trade-borrow,atol=1e-9,rtol=0);comparisons.append(dict(arm=arm,control=control,rule=rule,fee=fee,gross_delta_bp=gross,extra_trading_bp=trade,extra_borrow_bp=borrow,**paired(a.net.to_numpy(),b.net.to_numpy())))
 pd.DataFrame(comparisons).to_csv(OUT/'paired.csv',index=False);pd.DataFrame(directions).to_csv(OUT/'directions.csv',index=False);bridge_rows=weekly.loc[weekly.date.isin(signals.index[bridge])];bridge_rows.to_csv(OUT/'one_week_bridge.csv',index=False)
 from replay_equal_weight_model_books import legacy_inputs
 old,old_dates,_,gaps,*_=legacy_inputs();oldtruth=gaps[old_dates.get_indexer(signals.index)]>0;gross_targets=[]
 for day in signals.index:
  f=frame.loc[frame.date.eq(day)].set_index('symbol');long,short=books['L20'][day][0],books['S10'][day][1];lg=sum(float(f.at[s,'long_r']) if bool(f.at[s,'long_entry']) and np.isfinite(f.at[s,'long_r']) else 0. for s in long)/20;sg=-sum(float(f.at[s,'short_r']) if bool(f.at[s,'short_entry']) and np.isfinite(f.at[s,'short_r']) else 0. for s in short)/10;gross_targets.append(dict(date=day,long_gross=lg,short_gross=sg))
 target=pd.DataFrame(gross_targets).set_index('date');target.to_csv(OUT/'new_book_gross_targets.csv');quality=[]
 for arm in signals:
  z=signals[arm].to_numpy();pred=z>0;prob=1/(1+np.exp(-z));quality.append(dict(arm=arm,n=295,old40_accuracy=float((pred==oldtruth).mean()),old40_balanced_accuracy=float(.5*(pred[oldtruth].mean()+(~pred[~oldtruth]).mean())),old40_bce=float(np.mean(np.logaddexp(0,z)-oldtruth*z)),new20_gross_accuracy=float((pred==(target.long_gross>target.short_gross)).mean())))
 pd.DataFrame(quality).to_csv(OUT/'quality.csv',index=False);verify();write(OUT/'complete.json',dict(status='complete',new_training=False,signals=5,metrics=20,weekly_rows=5900,yearly_rows=len(annual),matched_reference_rows=590,signal_lock_sha256=sha(selection),metric_sha256=sha(OUT/'metrics.csv'),registered_baseline_untouched=True,elapsed_seconds=time.perf_counter()-start));state('complete',result=read(OUT/'complete.json'))
if __name__=='__main__':
 try:
  with threadpool_limits(limits=4):main()
 except BaseException as e:state('failed',error=repr(e));raise
