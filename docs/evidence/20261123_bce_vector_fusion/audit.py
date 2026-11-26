from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_vector_fusion_v1';PARENT=ROOT/'outputs/bce_backbone_factor_v1';HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 torch.set_num_threads(4);manifest=read(OUT/'input_manifest.json');done=read(OUT/'complete.json')
 for p,h in manifest['files'].items():assert sha(p)==h,p
 for p,h in manifest['source'].items():assert sha(OUT/p)==h,p
 assert sha(OUT/'validation_lock.json')==done['lock_sha256'] and sha(OUT/'metrics.csv')==done['metric_sha256']
 spec=importlib.util.spec_from_file_location('audit_head',OUT/'source/frozen_head.py');model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model);lock=read(OUT/'validation_lock.json');assert len(lock['selections'])==24
 trace=pd.read_csv(OUT/'training_loss.csv');snap=pd.read_csv(OUT/'parameter_snapshots.csv');assert len(trace)==2400
 vals=pd.read_csv(OUT/'validation_member_logits.csv').set_index('date');tests=pd.read_csv(OUT/'test_member_logits.csv').set_index('date');members={};target=None
 for r in lock['selections']:
  assert sha(r['path'])==lock['head_hashes'][str(Path(r['path']).resolve())];q=trace.loc[trace.arm.eq(r['arm'])&trace.head_seed.eq(r['encoder_seed'])];assert len(q)==100 and int(q.loc[q.val_bce.idxmin(),'step'])==r['step']
  s=snap.loc[snap.arm.eq(r['arm'])&snap.seed.eq(r['encoder_seed'])].set_index('step');assert s.at[10,'projection_sha256']==s.at[100,'projection_sha256']
  cp=torch.load(r['path'],weights_only=True,map_location='cpu');h=model.LegPool(False)
  if r['input_dim']==385:h.proj=nn.Linear(385,32)
  h.load_state_dict(cp['state']);h.eval();path=PARENT/f"OObest_s{r['encoder_seed']}_data.npz" if r['method']=='separate' else OUT/f"{r['method']}_data.npz"
  with np.load(path) as a:
   flat=a['base'].reshape(-1,r['input_dim']);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6)
   for phase,key,saved in [('validation','vx',vals),('test','hx',tests)]:
    with torch.no_grad():z=h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
    np.testing.assert_allclose(z,saved[r['arm']+'_s'+str(r['encoder_seed'])],atol=1e-7,rtol=0)
   y=a['vy']>0
   if target is None:target=y
   else:np.testing.assert_array_equal(target,y)
  if r['method']=='separate':
   ref=torch.load(PARENT/f"OObest_{r['suffix']}_f10_s{r['encoder_seed']}.pt",weights_only=True,map_location='cpu');assert all(torch.equal(v,ref['state'][k]) for k,v in cp['state'].items())
  np.testing.assert_allclose(float(q.val_bce.min()),r['val_bce'],atol=1e-8,rtol=0)
 for phase,source in [('validation',vals),('test',tests)]:
  saved=pd.read_csv(OUT/f'{phase}_logits.csv').set_index('date')
  for suffix in ('plain','fixed5'):
   z=np.mean([source[f'separate_{suffix}_f10_s{s}'] for s in (42,43,44)],axis=0);np.testing.assert_allclose(z,saved['separate_'+suffix],atol=1e-7,rtol=0)
  for r in lock['selections']:
   if r['method']=='separate':continue
   actual=source[r['arm']+'_s'+str(r['encoder_seed'])].to_numpy();expected=saved[f"{r['method']}_{r['suffix']}_s{r['encoder_seed']}"].to_numpy();np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0);np.testing.assert_array_equal(actual>0,expected>0)
 w=pd.read_parquet(OUT/'weekly.parquet');m=pd.read_csv(OUT/'metrics.csv');assert len(w)==23600 and len(m)==80 and not w.duplicated(['arm','rule','fee','date']).any()
 np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in m.itertuples():
  q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');assert len(q)==295;x=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)]
  values=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4];np.testing.assert_allclose(values,[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 assert read(OUT/'alignment_selfcheck.json')['status']=='passed';a=pd.read_csv(OUT/'alignment_diagnostics.csv');assert (a.after_mse<=a.before_mse+1e-10).all()
 diag=pd.read_csv(OUT/'prediction_diagnostics.csv');joined=m.merge(diag.loc[diag.phase.eq('test')].drop(columns='phase'),on='arm',validate='many_to_one');joined.to_csv(HERE/'all_metrics_with_accuracy.csv',index=False)
 result=dict(status='passed',input_hashes=len(manifest['files']),source_hashes=len(manifest['source']),heads=24,head_rows=2400,member_logit_checks=48,metric_rows=80,weekly_rows=23600,parent_heads_exact=6,train_only_alignment=True,limitations='No independent second stock-level execution replay; single-head seed42 primary,43/44 sensitivity, no seed selection.')
 (HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
