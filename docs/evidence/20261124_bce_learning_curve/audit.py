from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_learning_curve_v1';PARENT=ROOT/'outputs/bce_backbone_factor_v1';HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 torch.set_num_threads(4);manifest=read(OUT/'input_manifest.json');done=read(OUT/'complete.json')
 for p,h in manifest['files'].items():assert sha(p)==h,p
 for p,h in manifest['source'].items():assert sha(OUT/p)==h,p
 lock=read(OUT/'validation_lock.json');policy=read(OUT/'policy_selection_lock.json');assert sha(OUT/'validation_lock.json')==policy['head_lock_sha256'];assert sha(OUT/'policy_selection_lock.json')==done['selection_sha256'];assert len(lock['selections'])==108
 trace=pd.read_csv(OUT/'training_loss.csv');snap=pd.read_csv(OUT/'parameter_snapshots.csv');assert len(trace)==21600
 subsets=read(OUT/'training_subsets.json');assert set(subsets['128']['indices'])<set(subsets['256']['indices'])<set(subsets['473']['indices']);np.testing.assert_array_equal(subsets['473']['indices'],np.arange(473))
 spec=importlib.util.spec_from_file_location('curve_audit_head',OUT/'source/frozen_head.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 def model(width):
  h=module.LegPool(False)
  if width!=32:h.proj=nn.Linear(129,width);h.norm=nn.LayerNorm(width);h.ffn=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width));h.final_norm=nn.LayerNorm(width);h.output=nn.Linear(2*width,1)
  return h
 data={}
 for seed in (42,43,44):
  with np.load(PARENT/f'OObest_s{seed}_data.npz') as a:data[seed]={k:a[k].copy() for k in ('base','vx','vy','hx')}
 valparts={};target=data[42]['vy']>0;selected_names={(r['family'],r['suffix']) for r in policy['chosen']};testparts={};checks=[]
 for r in lock['selections']:
  assert sha(r['path'])==lock['head_hashes'][str(Path(r['path']).resolve())];q=trace.loc[trace.arm.eq(r['arm'])&trace.head_seed.eq(r['encoder_seed'])];assert len(q)==r['budget'] and int(q.loc[q.val_bce.idxmin(),'step'])==r['step']
  sn=snap.loc[snap.arm.eq(r['arm'])&snap.seed.eq(r['encoder_seed'])].set_index('step');assert sn.at[10,'projection_sha256']==sn.at[r['budget'],'projection_sha256']
  cp=torch.load(r['path'],weights_only=True,map_location='cpu');a=data[r['encoder_seed']];ids=subsets[str(r['n'])]['indices'];flat=a['base'][ids].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6);h=model(r['width']);h.load_state_dict(cp['state']);h.eval()
  with torch.no_grad():z=h((torch.from_numpy(a['vx'])-cp['mu'])/cp['sd']).flatten().numpy()
  np.testing.assert_allclose(np.mean(np.logaddexp(0,z)-target*z),r['val_bce'],atol=2e-7,rtol=0);valparts.setdefault((r['family'],r['suffix']),[]).append(z)
  if (r['family'],r['suffix']) in selected_names or r['family']=='N473_W32_B100':
   with torch.no_grad():testparts.setdefault((r['family'],r['suffix']),[]).append(h((torch.from_numpy(a['hx'])-cp['mu'])/cp['sd']).flatten().numpy())
  if r['family']=='N473_W32_B100':
   ref=torch.load(PARENT/f"OObest_{r['suffix']}_f10_s{r['encoder_seed']}.pt",weights_only=True,map_location='cpu');assert all(torch.equal(v,ref['state'][k]) for k,v in cp['state'].items())
  checks.append(dict(family=r['family'],suffix=r['suffix'],seed=r['encoder_seed'],selected_step=r['step'],budget=r['budget']))
 curve=pd.read_csv(OUT/'validation_learning_curves.csv');assert len(curve)==36
 for r in curve.itertuples():
  parts=valparts[r.family,r.suffix];assert len(parts)==3;z=np.mean(parts,axis=0);np.testing.assert_allclose(np.mean(np.logaddexp(0,z)-target*z),r.validation_bce,atol=2e-7,rtol=0)
 for r in policy['chosen']:
  g=curve.loc[curve.suffix.eq(r['suffix'])];best=g.loc[g.validation_bce.le(g.validation_bce.min()+1e-12)].sort_values(['n','width','budget']).iloc[0];assert r['family']==best.family
 sig=pd.read_csv(OUT/'test_logits.csv').set_index('date')
 for r in policy['chosen']:
  np.testing.assert_allclose(np.mean(testparts[r['family'],r['suffix']],axis=0),sig['selected_'+r['suffix']],atol=1e-7,rtol=0)
 for suffix in ('plain','fixed5'):np.testing.assert_allclose(np.mean(testparts['N473_W32_B100',suffix],axis=0),sig['baseline_'+suffix],atol=2e-6,rtol=0);np.testing.assert_array_equal(np.mean(testparts['N473_W32_B100',suffix],axis=0)>0,sig['baseline_'+suffix]>0)
 for n in (128,256,473):
  for w in (16,32,64):
   for seed in (42,43,44):
    for suffix in ('plain','fixed5'):
     a=trace.loc[trace.family.eq(f'N{n}_W{w}_B100')&trace.head_seed.eq(seed)&trace.suffix.eq(suffix)].sort_values('step');b=trace.loc[trace.family.eq(f'N{n}_W{w}_B300')&trace.head_seed.eq(seed)&trace.suffix.eq(suffix)&trace.step.le(100)].sort_values('step');np.testing.assert_array_equal(a[['train_bce','val_bce']],b[['train_bce','val_bce']])
 m=pd.read_csv(OUT/'metrics.csv');w=pd.read_parquet(OUT/'weekly.parquet');assert len(m)==16 and len(w)==4720 and not w.duplicated(['arm','rule','fee','date']).any();np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in m.itertuples():
  q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');x=q.net.to_numpy();assert len(x)==295;nav=np.r_[1.,np.cumprod(1+x)];np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4],[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 pd.DataFrame(checks).to_csv(HERE/'selected_steps.csv',index=False)
 with np.load(PARENT/'OObest_s42_data.npz') as a:
  support=[]
  for n in (128,256,473):
   ids=subsets[str(n)]['indices'];support.append(dict(n=n,positive_fraction=float((a['y'][ids]>0).mean()),first_date=subsets[str(n)]['dates'][0],last_date=subsets[str(n)]['dates'][-1],years=len(set(pd.to_datetime(subsets[str(n)]['dates']).year))))
 pd.DataFrame(support).to_csv(HERE/'training_support.csv',index=False)
 diag=pd.read_csv(OUT/'test_diagnostics.csv');m.merge(diag,on='arm',validate='many_to_one').to_csv(HERE/'metrics_with_accuracy.csv',index=False)
 result=dict(status='passed',input_hashes=len(manifest['files']),source_hashes=len(manifest['source']),head_checks=108,gradient_records=21600,validation_ensemble_curves=36,budget_prefix_checks=54,baseline_heads_exact=6,selected_ensembles=2,metric_rows=16,weekly_rows=4720,limitations='3 sample sizes/3 widths/2 budgets pilot; no power law or economic return scaling established; no independent stock-level second replay.')
 (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
