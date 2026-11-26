from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_bce_vector_fusion import read,sha
from complementary_books_data import evaluation_frame
ROOT=Path.cwd();OUT=ROOT/'outputs/p6_linear_bce48_transfer_v1';HERE=Path(__file__).resolve().parent
def main():
 manifest=read(OUT/'input_manifest.json');done=read(OUT/'complete.json')
 for p,h in manifest['files'].items():assert sha(p)==h,p
 for p,h in manifest['source'].items():assert sha(OUT/p)==h,p
 registry=read(ROOT/'docs/evidence/20261123_combination_baseline/manifest.json')
 for p,h in registry['files'].items():assert sha(ROOT/p)==h,p
 assert sha(OUT/'signal_lock.json')==done['signal_lock_sha256'] and sha(OUT/'metrics.csv')==done['metric_sha256']
 sig=pd.read_csv(OUT/'frozen_signals.csv',parse_dates=['date']).set_index('date');book=pd.read_csv(OUT/'frozen_baskets.csv',parse_dates=['date']).set_index(['book','date']);assert sig.shape==(295,5)
 lock=read(OUT/'signal_lock.json');assert sha(OUT/'frozen_signals.csv')==lock['signal_sha256'] and sha(OUT/'frozen_baskets.csv')==lock['baskets_sha256']
 _,frame,schedule=evaluation_frame('test');assert len(schedule)==295;symbols=pd.Index(sorted(frame.symbol.unique()));tables={}
 for rule in ('full','wide'):
  values=[]
  for day in sig.index:
   f=frame.loc[frame.date.eq(day)].set_index('symbol');long=book.at[('L20' if rule=='full' else 'LS50',day),'longs'].split('|');short=book.at[('S10' if rule=='full' else 'LS50',day),'shorts'].split('|');assert len(long)<=20 and len(short)<=10 and set(long+short)<=set(f.index)
   if rule=='wide':assert not set(long)&set(short)
   l=np.zeros(len(symbols));s=l.copy()
   for stock in long:
    if bool(f.at[stock,'long_entry']):l[symbols.get_loc(stock)]=1/20
   for stock in short:
    if bool(f.at[stock,'short_entry']):s[symbols.get_loc(stock)]=1/10
   values.append((l,s,f.long_r.reindex(symbols).fillna(0).to_numpy(),f.short_r.reindex(symbols).fillna(0).to_numpy(),float(f.borrow_days.iloc[0])))
  tables[rule]=values
 w=pd.read_parquet(OUT/'weekly.parquet');m=pd.read_csv(OUT/'metrics.csv');assert len(w)==5900 and len(m)==20 and not w.duplicated(['arm','rule','trade_bps','date']).any();replayed=[]
 for r in m.itertuples():
  q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.trade_bps.eq(r.trade_bps)].set_index('date').loc[sig.index];assert len(q)==295;previous=np.zeros(len(symbols));rows=[];pred=sig[r.arm]>0;shares=pred.astype(float).to_numpy() if r.rule=='full' else np.where(pred,.7,.4)
  for share,(l,s,lr,sr,days) in zip(shares,tables[r.rule]):
   target=share*l-(1-share)*s;pos=np.maximum(target,0);neg=np.minimum(target,0);lt=np.abs(pos-np.maximum(previous,0)).sum();st=np.abs(neg-np.minimum(previous,0)).sum();lc=lt*r.trade_bps/1e4;sc=st*r.trade_bps/1e4;borrow=-neg.sum()*r.borrow_annual*days/365;lg=float(pos@lr);sg=float(neg@sr);ln=lg-lc;sn=sg-sc-borrow;net=ln+sn;rows.append([net,lg+sg,lt+st,lc+sc,borrow,ln,sn]);previous=target*(1+np.where(target<0,sr,lr))/(1+net)
  fields=['net','gross_ret','turnover','trading_cost','borrow_cost','long_net','short_net'];error=float(np.abs(q[fields].to_numpy()-rows).max());np.testing.assert_allclose(q[fields],rows,atol=1e-12,rtol=0);replayed.append(dict(arm=r.arm,rule=r.rule,fee=r.trade_bps,rows=295,max_error=error))
  x=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)];years=(q.exit_at.iloc[-1]-q.entry_at.iloc[0]).total_seconds()/86400/365.2425
  np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4],[r.cagr,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 pd.DataFrame(replayed).to_csv(HERE/'independent_replay.csv',index=False)
 ref=pd.read_parquet(ROOT/'outputs/p6_linear_frozen_bce_v1/weekly.parquet')
 for fee in (10,30):
  a=w.loc[w.arm.eq('registered32_fixed5')&w.rule.eq('full')&w.trade_bps.eq(fee)];b=ref.loc[ref.arm.eq('P6_MUON_SQRELU_linear')&ref['mode'].eq('frozen_bce')&ref.trade_bps.eq(fee)];q=a.merge(b,on='date',validate='one_to_one');assert len(q)==295
  for col in ('net','gross_ret','turnover','trading_cost','borrow_cost','long_w','short_w'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
 bridge=[]
 for rule in ('full','wide'):
  for fee in (10,30):
   a=w.loc[w.arm.eq('controlled32_fixed5')&w.rule.eq(rule)&w.trade_bps.eq(fee)].set_index('date');b=w.loc[w.arm.eq('registered32_fixed5')&w.rule.eq(rule)&w.trade_bps.eq(fee)].set_index('date');d=a.net-b.net
   for date in d.index[np.abs(d)>1e-14]:bridge.append(dict(rule=rule,fee=fee,date=date,net_delta_bp=float(d.at[date]*1e4),gross_delta_bp=float((a.gross_ret-b.gross_ret).at[date]*1e4),trade_delta_bp=float((a.trading_cost-b.trading_cost).at[date]*1e4),borrow_delta_bp=float((a.borrow_cost-b.borrow_cost).at[date]*1e4)))
 pd.DataFrame(bridge).to_csv(HERE/'registered_controlled_bridge.csv',index=False)
 target=pd.read_csv(OUT/'new_book_gross_targets.csv',parse_dates=['date']).set_index('date').loc[sig.index]
 for arm in sig:
  q=w.loc[w.arm.eq(arm)&w.rule.eq('full')&w.trade_bps.eq(10)].set_index('date').loc[sig.index];np.testing.assert_allclose(q.gross_ret,np.where(sig[arm]>0,target.long_gross,target.short_gross),atol=1e-12,rtol=0)
 quality=pd.read_csv(OUT/'quality.csv');m.merge(quality,on='arm',validate='many_to_one').to_csv(HERE/'metrics_with_quality.csv',index=False)
 result=dict(status='passed',registered_identity_files=len(registry['files']),input_hashes=len(manifest['files']),source_hashes=len(manifest['source']),parent_source_drift=len(manifest['parent_source_drift']),independent_stock_replay_policies=20,independent_stock_replay_rows=5900,metric_rows=20,registered_reference_rows=590,registered_signal_unchanged=True,training=False,limitations='already-read historical transfer; width48 user-chosen from prior test, not original validation winner; no deployment or independent future')
 (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
