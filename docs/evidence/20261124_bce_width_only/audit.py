from pathlib import Path
import json,importlib.util
import numpy as np
import pandas as pd
import torch
from torch import nn
from run_bce_vector_fusion import sha,read
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_width_only_v1';DATA=ROOT/'outputs/bce_backbone_factor_v1';HERE=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(4);m=read(OUT/'input_manifest.json');done=read(OUT/'complete.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/p)==h,p
 assert sha(OUT/'metrics.csv')==done['metrics_sha256'] and sha(OUT/'width_selection_lock.json')==done['selection_sha256'];lock=read(OUT/'validation_lock.json');assert len(lock['selections'])==18 and sum(not r['reused'] for r in lock['selections'])==6
 assert sha(OUT/'validation_lock.json')==read(OUT/'width_selection_lock.json')['head_lock_sha256']
 t=pd.read_csv(OUT/'training_loss.csv');sn=pd.read_csv(OUT/'parameter_snapshots.csv');assert len(t)==1800
 spec=importlib.util.spec_from_file_location('width_audit_head',OUT/'source/frozen_head.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def model(width):
  h=mod.LegPool(False)
  if width!=32:h.proj=nn.Linear(129,width);h.norm=nn.LayerNorm(width);h.ffn=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width));h.final_norm=nn.LayerNorm(width);h.output=nn.Linear(2*width,1)
  return h.eval()
 data={}
 for seed in (42,43,44):
  with np.load(DATA/f'OObest_s{seed}_data.npz') as a:data[seed]={k:a[k].copy() for k in ('base','vx','vy','hx')}
 vals={};tests={};target=data[42]['vy']>0;rows=[]
 for r in lock['selections']:
  assert sha(r['path'])==lock['head_hashes'][str(Path(r['path']).resolve())];q=t[t.arm.eq(r['arm'])&t.head_seed.eq(r['encoder_seed'])];assert len(q)==100 and int(q.loc[q.val_bce.idxmin(),'step'])==r['step'];s=sn[sn.arm.eq(r['arm'])&sn.seed.eq(r['encoder_seed'])].set_index('step');assert s.at[10,'projection_sha256']==s.at[100,'projection_sha256']
  cp=torch.load(r['path'],weights_only=True,map_location='cpu');a=data[r['encoder_seed']];flat=a['base'].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6);h=model(r['width']);h.load_state_dict(cp['state'])
  with torch.no_grad():z=h((torch.from_numpy(a['vx'])-cp['mu'])/cp['sd']).flatten().numpy();test=h((torch.from_numpy(a['hx'])-cp['mu'])/cp['sd']).flatten().numpy()
  np.testing.assert_allclose(np.mean(np.logaddexp(0,z)-target*z),r['val_bce'],atol=2e-7,rtol=0);vals.setdefault((r['width'],r['suffix']),[]).append(z);tests.setdefault((r['width'],r['suffix']),[]).append(test)
  if r['width']==32:
   ref=torch.load(DATA/f"OObest_{r['suffix']}_f10_s{r['encoder_seed']}.pt",weights_only=True,map_location='cpu');assert all(torch.equal(v,ref['state'][k]) for k,v in cp['state'].items())
  rows.append(dict(width=r['width'],suffix=r['suffix'],seed=r['encoder_seed'],step=r['step'],val_bce=r['val_bce'],parameters=sum(p.numel() for p in h.parameters()),reused=r['reused']))
 curve=pd.read_csv(OUT/'validation_curve.csv');sig=pd.read_csv(OUT/'test_logits.csv').set_index('date')
 for r in curve.itertuples():
  z=np.mean(vals[r.width,r.suffix],axis=0);np.testing.assert_allclose(np.mean(np.logaddexp(0,z)-target*z),r.validation_bce,atol=2e-7,rtol=0);np.testing.assert_allclose(np.mean(tests[r.width,r.suffix],axis=0),sig[f'W{r.width}_{r.suffix}'],atol=1e-7,rtol=0)
 for r in read(OUT/'width_selection_lock.json')['chosen']:
  g=curve[curve.suffix.eq(r['suffix'])];best=g.loc[g.validation_bce.le(g.validation_bce.min()+1e-12)].sort_values('width').iloc[0];assert r['width']==best.width
 metrics=pd.read_csv(OUT/'metrics.csv');w=pd.read_parquet(OUT/'weekly.parquet');assert len(metrics)==24 and len(w)==7080 and not w.duplicated(['arm','rule','fee','date']).any();np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in metrics.itertuples():
  q=w[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');x=q.net.to_numpy();assert len(x)==295;nav=np.r_[1.,np.cumprod(1+x)];np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4],[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 pd.DataFrame(rows).to_csv(HERE/'selected_steps.csv',index=False);metrics.merge(pd.read_csv(OUT/'test_diagnostics.csv'),on='arm',validate='many_to_one').to_csv(HERE/'metrics_with_accuracy.csv',index=False)
 result=dict(status='passed',new_heads=6,reused_heads=12,records=1800,new_gradient_steps=600,validation_ensembles=6,metric_rows=24,weekly_rows=7080,fixed_train_weeks=473,fixed_update_budget=100,baseline_heads_exact=6,input_hashes=len(m['files']),source_hashes=len(m['source']),limitations='historical width ablation; no independent future or second stock-level replay')
 (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
