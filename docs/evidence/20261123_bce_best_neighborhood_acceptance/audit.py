from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_best_neighborhood_v1';HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 done=read(OUT/'complete.json');manifest=read(OUT/'input_manifest.json')
 for p,h in manifest['files'].items():assert sha(p)==h,p
 for p,h in manifest['source'].items():assert sha(OUT/'source'/p)==h,p
 assert sha(OUT/'metrics.csv')==done['metrics_sha256'] and sha(OUT/'scan_selection_lock.json')==done['selection_sha256']
 assert sha(OUT/'scan_selection_lock.json')==sha(OUT/'recovery_20261123_finish/scan_selection_lock.json')
 trace=pd.read_csv(OUT/'training_loss.csv');snap=pd.read_csv(OUT/'parameter_snapshots.csv');heads=read(OUT/'validation_lock.json')['selections'];assert len(trace)==15000 and len(heads)==150
 for r in heads:
  assert sha(r['path'])==read(OUT/'validation_lock.json')['head_hashes'][str(Path(r['path']).resolve())]
  g=trace.loc[trace.arm.eq(r['arm'])&trace.head_seed.eq(r['encoder_seed'])];assert len(g)==100 and int(g.loc[g.val_bce.idxmin(),'step'])==r['step']
  s=snap.loc[snap.arm.eq(r['arm'])&snap.seed.eq(r['encoder_seed'])].set_index('step');assert s.at[10,'projection_sha256']==s.at[100,'projection_sha256']
 w=pd.read_parquet(OUT/'weekly.parquet');m=pd.read_csv(OUT/'metrics.csv');assert len(m)==784 and len(w)==231280 and not w.duplicated(['arm','rule','fee','date']).any()
 np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in m.itertuples():
  q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');assert len(q)==295;x=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)]
  np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4],[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 v=pd.read_csv(OUT/'validation_curve.csv');chosen=read(OUT/'scan_selection_lock.json')['chosen']
 for r in chosen:
  g=v[v.suffix.eq(r['suffix'])];assert r['delta']==int(g.loc[g.validation_bce.le(g.validation_bce.min()+1e-12)].sort_values('delta').iloc[0].delta)
 configs=pd.read_csv(OUT/'diagnostic_configurations.csv');assert len(configs)==194
 sig=pd.read_csv(OUT/'test_logits.csv').set_index('date');directions=pd.read_csv(OUT/'test_direction_changes.csv').set_index('arm')
 summaries=[]
 for axis in ('joint','only42','only43','only44'):
  for suffix in ('plain','fixed5'):
   for radius in (1,3,6,12):
    cfg=configs.loc[configs.axis.eq(axis)&configs.suffix.eq(suffix)&configs[['offset42','offset43','offset44']].abs().max(axis=1).le(radius)]
    arms=cfg.arm.tolist()
    if axis!='joint':arms.append('joint_12_'+suffix)
    assert len(arms)==2*radius+1
    control='refold_'+suffix;diff=[int(((sig[a]>0)!=(sig[control]>0)).sum()) for a in arms]
    for arm,num in zip(arms,diff):assert num==int(directions.at[arm,'changed_weeks'])
    for rule in ('wide','full'):
     for fee in (10,30):
      g=m.loc[m.arm.isin(arms)&m.rule.eq(rule)&m.fee.eq(fee)];ref=m.loc[m.arm.eq(control)&m.rule.eq(rule)&m.fee.eq(fee)].iloc[0]
      rows=dict(axis=axis,suffix=suffix,radius=radius,rule=rule,fee=fee,n=len(g),median_changed_weeks=float(np.median(diff)),max_changed_weeks=max(diff),center_annual=ref.annual_calendar,median_annual=float(g.annual_calendar.median()),worst_annual=float(g.annual_calendar.min()),best_annual=float(g.annual_calendar.max()),fraction_below_center_2pp=float((g.annual_calendar<ref.annual_calendar-.02).mean()),fraction_below_center_5pp=float((g.annual_calendar<ref.annual_calendar-.05).mean()))
      for col in ('worst10_avg','long_bp','short_bp','sharpe','max_drawdown'):
       rows['median_'+col]=float(g[col].median());rows['worst_'+col]=float(g[col].max() if col=='max_drawdown' else g[col].min())
      summaries.append(rows)
 pd.DataFrame(summaries).to_csv(HERE/'stability_with_center.csv',index=False)
 result=dict(status='passed',heads=150,metric_rows=784,weekly_rows=231280,diagnostic_configurations=194,summary_rows=128,selection_unchanged=True,summary_includes_center=True,limitations='No independent stock-level second replay; historical robustness diagnostic, not future confirmation.')
 (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
