"""Only change allocation-head width, retaining all473 weeks and100 updates."""
import json,importlib.util,shutil,os,time,runpy
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from run_bce_vector_fusion import read,write,sha
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_width_only_v1';PRIOR=ROOT/'outputs/bce_learning_curve_v1';DATA=ROOT/'outputs/bce_backbone_factor_v1';SEEDS=(42,43,44)
def state(status,**kw):write(OUT/'state.json',dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**kw))
def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/p)==h,p

def run():
 OUT.mkdir(exist_ok=True);(OUT/'source').mkdir(exist_ok=True)
 if not (OUT/'input_manifest.json').exists():
  shutil.copyfile(PRIOR/'source/frozen_head.py',OUT/'source/frozen_head.py');shutil.copyfile(Path(__file__),OUT/'source/run_bce_width_only.py');m=read(PRIOR/'input_manifest.json');files=dict(m['files']);paths=[ROOT/'docs/research_20261124_bce_width_only_protocol.md',PRIOR/'validation_lock.json',PRIOR/'training_loss.csv',PRIOR/'parameter_snapshots.csv']
  old=read(PRIOR/'validation_lock.json')
  for r in old['selections']:
   if r['n']==473 and r['budget']==100 and r['width'] in (32,64):paths.append(Path(r['path']))
  for p in paths:files[str(p.resolve())]=sha(p)
  write(OUT/'input_manifest.json',dict(files=files,source={str(p.relative_to(OUT)):sha(p) for p in (OUT/'source').glob('*.py')},widths=[32,48,64],new_heads=6,reused_heads=12))
 verify();torch.set_num_threads(4);spec=importlib.util.spec_from_file_location('width_head',OUT/'source/frozen_head.py');hmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(hmod);Original=hmod.LegPool
 class WidthPool(Original):
  def __init__(self,w):
   nn.Module.__init__(self);self.proj=nn.Linear(129,w);self.two_queries=False;self.norm=nn.LayerNorm(w);self.ffn=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w));self.final_norm=nn.LayerNorm(w);self.output=nn.Linear(2*w,1)
 torch.manual_seed(42);a=Original(False).state_dict();torch.manual_seed(42);b=WidthPool(32).state_dict();assert all(torch.equal(v,b[k]) for k,v in a.items());write(OUT/'selfcheck.json',dict(status='passed',width32_initialization_exact=True,train_weeks=473,updates=100))
 data={}
 for seed in SEEDS:
  with np.load(DATA/f'OObest_s{seed}_data.npz') as f:data[seed]={k:f[k].copy() for k in f.files}
 for seed in SEEDS:
  for k in ('y','vy','aug_y','aug_w'):np.testing.assert_array_equal(data[seed][k],data[42][k])
 lockpath=OUT/'validation_lock.json';hmod.OUT=OUT;hashes={};hmod.record=lambda p:hashes.update({str(Path(p).resolve()):sha(p)})
 if lockpath.exists():selected=read(lockpath)['selections'];hashes=read(lockpath)['head_hashes']
 else:
  old=read(PRIOR/'validation_lock.json');trace=[];snap=[];checks=[];selected=[];reuse=[];cost=[];ot=pd.read_csv(PRIOR/'training_loss.csv');sn=pd.read_csv(PRIOR/'parameter_snapshots.csv');lc=pd.read_csv(PRIOR/'loss_checks.csv')
  for r in old['selections']:
   if r['n']!=473 or r['budget']!=100 or r['width'] not in (32,64):continue
   row=dict(r,reused=True);assert sha(row['path'])==old['head_hashes'][str(Path(row['path']).resolve())];hashes[str(Path(row['path']).resolve())]=sha(row['path']);q=ot.loc[ot.arm.eq(row['arm'])&ot.head_seed.eq(row['encoder_seed'])];assert len(q)==100 and int(q.loc[q.val_bce.idxmin(),'step'])==row['step'];selected.append(row);trace.extend(q.to_dict('records'));snap.extend(sn.loc[sn.arm.eq(row['arm'])&sn.seed.eq(row['encoder_seed'])].to_dict('records'));checks.extend(lc.loc[lc.arm.eq(row['arm'])&lc.seed.eq(row['encoder_seed'])].to_dict('records'));reuse.append(dict(width=row['width'],seed=row['encoder_seed'],suffix=row['suffix'],path=row['path'],step=row['step'],sha256=sha(row['path'])))
  assert len(selected)==12;hmod.LegPool=lambda _:WidthPool(48)
  for seed in SEEDS:
   a=data[seed];flat=a['base'].reshape(-1,129);mu=flat.mean(0);sd=flat.std(0)+1e-6
   for suffix in ('plain','fixed5'):
    state('training',width=48,seed=seed,suffix=suffix,completed=len(selected),total=18);x,y,w=(a['base'],a['y'],np.ones(473)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w']);start=time.perf_counter();r=hmod.fit(x,y,w,a['vx'],a['vy'],mu,sd,seed,'N473_W48_B100',suffix,'f10',sha(OUT/'input_manifest.json'),trace,snap,checks,budget=100);r.update(n=473,width=48,budget=100,reused=False,parameters=sum(p.numel() for p in WidthPool(48).parameters()));selected.append(r);cost.append(dict(seed=seed,suffix=suffix,seconds=time.perf_counter()-start))
  assert len(selected)==18 and len(trace)==1800
  for name,rows in [('training_loss',trace),('parameter_snapshots',snap),('loss_checks',checks),('reuse_inventory',reuse),('cost',cost)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
  write(lockpath,dict(selections=selected,head_hashes=hashes,manifest_sha256=sha(OUT/'input_manifest.json')))
 # All18 head checkpoints are locked; compute validation width selection before test forward.
 def predict(r,key):
  assert sha(r['path'])==hashes[str(Path(r['path']).resolve())];cp=torch.load(r['path'],weights_only=True,map_location='cpu');a=data[r['encoder_seed']];flat=a['base'].reshape(-1,129);np.testing.assert_array_equal(cp['mu'],flat.mean(0));np.testing.assert_array_equal(cp['sd'],flat.std(0)+1e-6);h=WidthPool(r['width']).eval();h.load_state_dict(cp['state'])
  if r['width']==32:
   ref=torch.load(DATA/f"OObest_{r['suffix']}_f10_s{r['encoder_seed']}.pt",weights_only=True,map_location='cpu');assert all(torch.equal(v,ref['state'][k]) for k,v in cp['state'].items())
  with torch.no_grad():return h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
 val={};curves=[];targets=data[42]['vy']>0
 for width in (32,48,64):
  for suffix in ('plain','fixed5'):
   rows=sorted([r for r in selected if r['width']==width and r['suffix']==suffix],key=lambda r:r['encoder_seed']);assert len(rows)==3;z=np.mean([predict(r,'vx') for r in rows],axis=0);arm=f'W{width}_{suffix}';val[arm]=z;curves.append(dict(width=width,suffix=suffix,validation_bce=float(np.mean(np.logaddexp(0,z)-targets*z)),steps='/'.join(str(r['step']) for r in rows)))
 curve=pd.DataFrame(curves);curve.to_csv(OUT/'validation_curve.csv',index=False);chosen=[]
 for suffix in ('plain','fixed5'):
  g=curve[curve.suffix.eq(suffix)];chosen.append(g.loc[g.validation_bce.le(g.validation_bce.min()+1e-12)].sort_values('width').iloc[0].to_dict())
 policy=OUT/'width_selection_lock.json';payload=dict(chosen=chosen,head_lock_sha256=sha(lockpath),rule='minimum ensemble validation BCE; smallestwidth tie1e-12; all registered widths reported on test')
 if policy.exists():assert read(policy)==payload
 else:write(policy,payload)
 dates=read(ROOT/'outputs/bce_old_roster_vectors_v1/dates.json');signals={}
 for width in (32,48,64):
  for suffix in ('plain','fixed5'):signals[f'W{width}_{suffix}']=np.mean([predict(r,'hx') for r in sorted([x for x in selected if x['width']==width and x['suffix']==suffix],key=lambda r:r['encoder_seed'])],axis=0)
 days=pd.DatetimeIndex(dates['test']);sig=pd.DataFrame(signals,index=days).rename_axis('date');sig.to_csv(OUT/'test_logits.csv');pd.DataFrame(val,index=pd.DatetimeIndex(dates['validation'])).rename_axis('date').to_csv(OUT/'validation_logits.csv')
 from replay_equal_weight_model_books import legacy_inputs,locked_history
 d,dd,_,gaps,*_=legacy_inputs();y=gaps[dd.get_indexer(days)]>0;diags=[];changes=[]
 for arm in sig:
  z=sig[arm].to_numpy();prob=1/(1+np.exp(-z));pred=z>0;diags.append(dict(arm=arm,n=295,accuracy=float((pred==y).mean()),balanced_accuracy=float(.5*(pred[y].mean()+(~pred[~y]).mean())),bce=float(np.mean(np.logaddexp(0,z)-y*z)),brier=float(np.mean((prob-y)**2))));suffix='fixed5' if 'fixed5' in arm else 'plain';mask=pred!=(sig['W32_'+suffix]>0);changes.append(dict(arm=arm,changed_weeks=int(mask.sum()),changed_dates='|'.join(days[mask].strftime('%Y-%m-%d'))))
 pd.DataFrame(diags).to_csv(OUT/'test_diagnostics.csv',index=False);pd.DataFrame(changes).to_csv(OUT/'directions.csv',index=False);frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(days)];scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dd.get_loc(day)])) for day in days],ignore_index=True);source=frame.loc[frame.date.isin(days)].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
 engine=runpy.run_path(str(ROOT/'outputs/bce_equiv_init_v1/run.py'))['replay'];m,w=engine(source,schedule,sig);assert len(m)==24 and len(w)==7080;np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);parent=pd.read_parquet(DATA/'weekly.parquet')
 for suffix in ('plain','fixed5'):
  q=w[w.arm.eq('W32_'+suffix)].merge(parent[parent.arm.eq('OObest_'+suffix+'_f10')],on=['date','rule','fee'],validate='one_to_one');assert len(q)==1180
  for col in ('net','gross_ret','trading_cost','borrow_cost','long_net','short_net','turnover'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
 m.to_csv(OUT/'metrics.csv',index=False);w.to_parquet(OUT/'weekly.parquet',index=False)
 from replay_kit_risk import paired
 pairs=[]
 for width in (48,64):
  for suffix in ('plain','fixed5'):
   for rule in ('wide','full'):
    for fee in (10,30):
     a=w.loc[w.arm.eq(f'W{width}_{suffix}')&w.rule.eq(rule)&w.fee.eq(fee)].sort_values('date');b=w.loc[w.arm.eq('W32_'+suffix)&w.rule.eq(rule)&w.fee.eq(fee)].sort_values('date');pairs.append(dict(width=width,suffix=suffix,rule=rule,fee=fee,**paired(a.net.to_numpy(),b.net.to_numpy())))
 pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False);verify();write(OUT/'complete.json',dict(status='complete',new_heads=6,reused_heads=12,total_heads=18,training_rows_including_reuse=1800,new_gradient_steps=600,metric_rows=24,weekly_rows=7080,selection_sha256=sha(policy),metrics_sha256=sha(OUT/'metrics.csv')));state('complete',result=read(OUT/'complete.json'))
if __name__=='__main__':
 try:
  with threadpool_limits(limits=4):run()
 except BaseException as e:state('failed',error=repr(e));raise
