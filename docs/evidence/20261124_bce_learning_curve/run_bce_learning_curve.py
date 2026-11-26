"""Pilot data/capacity/update curves, selection on validation only."""
import importlib.util,json,os,time,runpy
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from run_bce_vector_fusion import read,write,sha
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_learning_curve_v1';PARENT=ROOT/'outputs/bce_backbone_factor_v1';SEEDS=(42,43,44)
def state(status,**kw):write(OUT/'state.json',dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**kw))
def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/p)==h,p

def prepare():
 if (OUT/'input_manifest.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'source').mkdir(exist_ok=True);s=(ROOT/'outputs/bce_vector_fusion_v1/source/frozen_head.py').read_text(encoding='utf8')
 before='mode,encoder_sha,trace,snapshots,checks):';assert s.count(before)==1;s=s.replace(before,'mode,encoder_sha,trace,snapshots,checks,budget=100):').replace('range(1,101)','range(1,budget+1)').replace('if step in (10,30,100):','if step in (10,30,100,budget):');(OUT/'source/frozen_head.py').write_text(s,encoding='utf8');(OUT/'source/run_bce_learning_curve.py').write_bytes(Path(__file__).read_bytes())
 m=read(ROOT/'outputs/bce_vector_fusion_v1/input_manifest.json');files=dict(m['files']);p=ROOT/'docs/research_20261123_bce_learning_curve_protocol.md';files[str(p)]=sha(p);p=ROOT/'outputs/bce_old_roster_vectors_v1/common_baskets.csv';files[str(p)]=sha(p)
 write(OUT/'input_manifest.json',dict(files=files,source={str(p.relative_to(OUT)):sha(p) for p in (OUT/'source').glob('*.py')},sample_sizes=[128,256,473],widths=[16,32,64],budgets=[100,300],seeds=SEEDS,heads=108));verify();state('prepared',heads=108)

def run():
 prepare();verify();torch.set_num_threads(4);spec=importlib.util.spec_from_file_location('curve_head',OUT/'source/frozen_head.py');head=importlib.util.module_from_spec(spec);spec.loader.exec_module(head);Original=head.LegPool
 class WidthPool(Original):
  def __init__(self,width):
   nn.Module.__init__(self);self.proj=nn.Linear(129,width);self.two_queries=False;self.norm=nn.LayerNorm(width);self.ffn=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width));self.final_norm=nn.LayerNorm(width);self.output=nn.Linear(2*width,1)
 torch.manual_seed(42);a=Original(False).state_dict();torch.manual_seed(42);b=WidthPool(32).state_dict();assert all(torch.equal(v,b[k]) for k,v in a.items())
 dates=read(ROOT/'outputs/bce_old_roster_vectors_v1/dates.json');train_dates=pd.DatetimeIndex(dates['train']);rng=np.random.default_rng(61118);buckets=[list(rng.permutation(np.flatnonzero(train_dates.year==year))) for year in sorted(set(train_dates.year))];order=[]
 while any(buckets):
  for bucket in buckets:
   if bucket:order.append(int(bucket.pop()))
 subsets={n:np.sort(order[:n]) for n in (128,256,473)};assert set(subsets[128])<set(subsets[256])<set(subsets[473]);np.testing.assert_array_equal(subsets[473],np.arange(473))
 roster=pd.read_csv(ROOT/'outputs/bce_old_roster_vectors_v1/common_baskets.csv');aug=roster.loc[roster.phase.eq('augmentation')];assert len(aug)==708;origins=train_dates.get_indexer(pd.to_datetime(aug.date));assert (origins>=0).all()
 write(OUT/'training_subsets.json',{str(n):dict(indices=ids.tolist(),dates=train_dates[ids].strftime('%Y-%m-%d').tolist()) for n,ids in subsets.items()});write(OUT/'selfcheck.json',dict(status='passed',width32_initialization_exact=True,nested_training_dates=True,augmentation_origins=708,full473_identity=True))
 data={}
 for seed in SEEDS:
  with np.load(PARENT/f'OObest_s{seed}_data.npz') as f:data[seed]={k:f[k].copy() for k in f.files}
 trace=[];snapshots=[];checks=[];selected=[];hashes={};cost=[];reproduced=[];head.OUT=OUT;head.record=lambda p:hashes.update({str(Path(p).resolve()):sha(p)})
 if (OUT/'validation_lock.json').exists():lock=read(OUT/'validation_lock.json');selected=lock['selections'];hashes=lock['head_hashes'];trace=pd.read_csv(OUT/'training_loss.csv').to_dict('records')
 else:
  for n in (128,256,473):
   ids=subsets[n];aug_ids=np.r_[ids,473+np.flatnonzero(np.isin(origins,ids))];assert len(aug_ids)>=n
   for width in (16,32,64):
    head.LegPool=lambda two_queries,w=width:WidthPool(w)
    for budget in (100,300):
     family=f'N{n}_W{width}_B{budget}'
     for seed in SEEDS:
      a=data[seed];flat=a['base'][ids].reshape(-1,129);mu=flat.mean(0);sd=flat.std(0)+1e-6
      for suffix in ('plain','fixed5'):
       x,y,weights=(a['base'][ids],a['y'][ids],np.ones(n)*473/n) if suffix=='plain' else (a['aug_x'][aug_ids],a['aug_y'][aug_ids],a['aug_w'][aug_ids]*(473/n));assert np.isclose(weights.sum(),473)
       state('training',n=n,width=width,budget=budget,seed=seed,suffix=suffix,completed=len(selected),total=108);start=time.perf_counter();row=head.fit(x,y,weights,a['vx'],a['vy'],mu,sd,seed,family,suffix,'f10',sha(OUT/'input_manifest.json'),trace,snapshots,checks,budget=budget);row.update(n=n,width=width,budget=budget,parameters=sum(p.numel() for p in WidthPool(width).parameters()));selected.append(row);cost.append(dict(family=family,seed=seed,suffix=suffix,seconds=time.perf_counter()-start))
       if n==473 and width==32 and budget==100:
        cp=torch.load(row['path'],weights_only=True,map_location='cpu');ref=torch.load(PARENT/f'OObest_{suffix}_f10_s{seed}.pt',weights_only=True,map_location='cpu');assert all(torch.equal(v,ref['state'][k]) for k,v in cp['state'].items());reproduced.append(dict(seed=seed,suffix=suffix,parameter_error=0))
  assert len(selected)==108 and len(trace)==21600;frame=pd.DataFrame(trace);prefix=[]
  for n in (128,256,473):
   for w in (16,32,64):
    for seed in SEEDS:
     for suffix in ('plain','fixed5'):
      a=frame.loc[frame.family.eq(f'N{n}_W{w}_B100')&frame.head_seed.eq(seed)&frame.suffix.eq(suffix)].sort_values('step');b=frame.loc[frame.family.eq(f'N{n}_W{w}_B300')&frame.head_seed.eq(seed)&frame.suffix.eq(suffix)&frame.step.le(100)].sort_values('step');np.testing.assert_array_equal(a[['train_bce','val_bce']],b[['train_bce','val_bce']]);prefix.append(dict(n=n,width=w,seed=seed,suffix=suffix,first100_exact=True))
  for name,rows in [('training_loss',trace),('parameter_snapshots',snapshots),('loss_checks',checks),('cost',cost),('baseline_reproduction',reproduced),('budget_prefix_checks',prefix)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
  write(OUT/'validation_lock.json',dict(selections=selected,head_hashes=hashes,manifest_sha256=sha(OUT/'input_manifest.json')))
 # All candidate heads are locked before ensemble policy selection and test forward.
 def predict(r,key):
  assert sha(r['path'])==hashes[str(Path(r['path']).resolve())];cp=torch.load(r['path'],weights_only=True,map_location='cpu');h=WidthPool(r['width']).eval();h.load_state_dict(cp['state']);a=data[r['encoder_seed']]
  with torch.no_grad():return h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
 targets=data[42]['vy']>0;curves=[];val={}
 for n in (128,256,473):
  for w in (16,32,64):
   for b in (100,300):
    family=f'N{n}_W{w}_B{b}'
    for suffix in ('plain','fixed5'):
     rows=[r for r in selected if r['family']==family and r['suffix']==suffix];assert len(rows)==3;z=np.mean([predict(r,'vx') for r in rows],axis=0);val[family+'_'+suffix]=z;curves.append(dict(n=n,width=w,budget=b,family=family,suffix=suffix,validation_bce=float(np.mean(np.logaddexp(0,z)-targets*z)),mean_member_step=float(np.mean([r['step'] for r in rows])),members_at_budget=sum(r['step']==b for r in rows)))
 curve=pd.DataFrame(curves);curve.to_csv(OUT/'validation_learning_curves.csv',index=False);pd.DataFrame(val,index=pd.DatetimeIndex(dates['validation'])).rename_axis('date').to_csv(OUT/'validation_logits.csv');chosen=[]
 for suffix in ('plain','fixed5'):
  g=curve[curve.suffix.eq(suffix)];r=g.loc[g.validation_bce.le(g.validation_bce.min()+1e-12)].sort_values(['n','width','budget']).iloc[0];chosen.append(r.to_dict())
 selection=OUT/'policy_selection_lock.json';payload=dict(chosen=chosen,head_lock_sha256=sha(OUT/'validation_lock.json'),selection='minimum ensemble validation BCE; ties smallN/smallW/smallB')
 if selection.exists():assert read(selection)==payload
 else:write(selection,payload)
 signals={}
 for r in chosen:
  rows=[x for x in selected if x['family']==r['family'] and x['suffix']==r['suffix']];signals['selected_'+r['suffix']]=np.mean([predict(x,'hx') for x in rows],axis=0)
 days=pd.DatetimeIndex(dates['test']);ref=pd.read_csv(ROOT/'outputs/bce_vector_fusion_v1/test_logits.csv',parse_dates=['date']).set_index('date').loc[days]
 for suffix in ('plain','fixed5'):signals['baseline_'+suffix]=ref['separate_'+suffix].to_numpy()
 sig=pd.DataFrame(signals,index=days).rename_axis('date');sig.to_csv(OUT/'test_logits.csv')
 from replay_equal_weight_model_books import legacy_inputs,locked_history
 d,dd,_,gaps,*_=legacy_inputs();y=gaps[dd.get_indexer(days)]>0;diags=[]
 for arm in sig:
  z=sig[arm].to_numpy();pred=z>0;p=1/(1+np.exp(-z));diags.append(dict(arm=arm,n=295,accuracy=float((pred==y).mean()),balanced_accuracy=float(.5*(pred[y].mean()+(~pred[~y]).mean())),bce=float(np.mean(np.logaddexp(0,z)-y*z)),brier=float(np.mean((p-y)**2))))
 pd.DataFrame(diags).to_csv(OUT/'test_diagnostics.csv',index=False);frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(days)];scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dd.get_loc(day)])) for day in days],ignore_index=True);source=frame.loc[frame.date.isin(days)].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
 engine=runpy.run_path(str(ROOT/'outputs/bce_equiv_init_v1/run.py'))['replay'];m,w=engine(source,schedule,sig);assert len(m)==16 and len(w)==4720;np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
 parent=pd.read_parquet(ROOT/'outputs/bce_vector_fusion_v1/weekly.parquet')
 for suffix in ('plain','fixed5'):
  q=w[w.arm.eq('baseline_'+suffix)].merge(parent[parent.arm.eq('separate_'+suffix)],on=['date','rule','fee'],validate='one_to_one');assert len(q)==1180;np.testing.assert_allclose(q.net_x,q.net_y,atol=1e-12,rtol=0)
 m.to_csv(OUT/'metrics.csv',index=False);w.to_parquet(OUT/'weekly.parquet',index=False);verify();write(OUT/'complete.json',dict(status='complete',heads=108,training_rows=21600,curve_configurations=36,selected_signals=2,metric_rows=16,weekly_rows=4720,selection_sha256=sha(selection)));state('complete',result=read(OUT/'complete.json'))
if __name__=='__main__':
 try:
  with threadpool_limits(limits=4):run()
 except BaseException as e:state('failed',error=repr(e));raise
