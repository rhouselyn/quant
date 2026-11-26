"""Fixed legacy task: separate heads vs raw/aligned mean and concat single heads."""
import ast,importlib.util,json,hashlib,os,runpy,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_vector_fusion_v1';PARENT=ROOT/'outputs/bce_backbone_factor_v1';SEEDS=(42,43,44);METHODS=('raw_mean','aligned_mean','concat')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
def state(status,**kw):write(OUT/'state.json',dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**kw))
def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/p)==h,p

def prepare():
 if (OUT/'input_manifest.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'source').mkdir(exist_ok=True)
 modelpath=ROOT/'scripts/attention_followup.py';fitpath=ROOT/'outputs/bce_freeze_steps_v1/run.py'
 def extract(path,names):
  s=path.read_text(encoding='utf8');lines=s.splitlines(keepends=True);tree=ast.parse(s);return '\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names)
 text='import copy,hashlib\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nMODES={"f10":10}\n'+extract(modelpath,{'LegPool'})+'\n'+extract(fitpath,{'tensor_sha','fit'})
 (OUT/'source/frozen_head.py').write_text(text,encoding='utf8');(OUT/'source/run_bce_vector_fusion.py').write_bytes(Path(__file__).read_bytes())
 files=dict(read(PARENT/'input_manifest.json')['files'])
 protocol=ROOT/'docs/research_20261123_bce_vector_fusion_protocol.md'
 for p in [protocol,modelpath,fitpath,ROOT/'outputs/bce_old_roster_vectors_v1/dates.json',ROOT/'outputs/bce_b0_best_v1/report.py',PARENT/'weekly.parquet',PARENT/'validation_lock.json',PARENT/'selected_steps.csv',*[PARENT/f'OObest_s{s}_data.npz' for s in SEEDS],*[PARENT/f'OObest_{a}_f10_s{s}.pt' for s in SEEDS for a in ('plain','fixed5')]]:files[str(p.resolve())]=sha(p)
 write(OUT/'input_manifest.json',dict(files=files,source={str(p.relative_to(OUT)):sha(p) for p in (OUT/'source').glob('*.py')},heads=24,methods=list(METHODS),seeds=SEEDS));state('prepared',heads=24)

def load_head():
 spec=importlib.util.spec_from_file_location('fusion_frozen_head',OUT/'source/frozen_head.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def alignment_selfcheck():
 rng=np.random.default_rng(71123);x=rng.normal(size=(256,8));rot=np.linalg.qr(rng.normal(size=(8,8)))[0];a=x@rot+2;b=x;mu=a.mean(0);ref=b.mean(0);u,_,vt=np.linalg.svd((a-mu).T@(b-ref),full_matrices=False);r=u@vt;err=float(np.abs((a-mu)@r+ref-b).max());assert err<1e-10;write(OUT/'alignment_selfcheck.json',dict(status='passed',known_rotation_error=err,no_validation_used=True))

def datasets():
 inputs={}
 for seed in SEEDS:
  with np.load(PARENT/f'OObest_s{seed}_data.npz') as a:inputs[seed]={k:a[k].copy() for k in a.files}
 ref=inputs[42]
 for seed in SEEDS:
  for k in ('y','vy','aug_y','aug_w'):np.testing.assert_array_equal(inputs[seed][k],ref[k])
  for k in ('base','aug_x','vx','hx'):np.testing.assert_array_equal(inputs[seed][k][...,-1],ref[k][...,-1])
 maps={};diagnostics=[];base=ref['base'][...,:128].reshape(-1,128).astype(np.float64);target_mu=base.mean(0)
 for seed in SEEDS:
  x=inputs[seed]['base'][...,:128].reshape(-1,128).astype(np.float64);mu=x.mean(0)
  if seed==42:r=np.eye(128)
  else:u,values,vt=np.linalg.svd((x-mu).T@(base-target_mu),full_matrices=False);r=u@vt
  np.testing.assert_allclose(r.T@r,np.eye(128),atol=1e-10,rtol=0);before=float(np.mean((x-base)**2));after=float(np.mean(((x-mu)@r+target_mu-base)**2));assert after<=before+1e-10
  maps[seed]=(mu.astype(np.float32),r.astype(np.float32));diagnostics.append(dict(seed=seed,fit_tokens=len(x),before_mse=before,after_mse=after,orthogonality_error=float(np.abs(r.T@r-np.eye(128)).max())))
 np.savez(OUT/'alignment.npz',reference_mu=target_mu,**{f'{field}_{seed}':v for seed,(mu,r) in maps.items() for field,v in [('mu',mu),('R',r)]});pd.DataFrame(diagnostics).to_csv(OUT/'alignment_diagnostics.csv',index=False)
 result={('separate',s):inputs[s] for s in SEEDS}
 for method in METHODS:
  values={}
  for key in ('aug_x','vx','hx'):
   arrays=[inputs[s][key][...,:128] for s in SEEDS]
   if method=='concat':z=np.concatenate(arrays,axis=-1)
   elif method=='raw_mean':z=np.mean(arrays,axis=0)
   else:z=np.mean([(x-maps[s][0])@maps[s][1]+target_mu.astype(np.float32) for s,x in zip(SEEDS,arrays)],axis=0)
   values[key]=np.concatenate((z,ref[key][...,-1:]),axis=-1).astype(np.float32);assert np.isfinite(values[key]).all()
  values['base']=values['aug_x'][:473].copy()
  for key in ('y','vy','aug_y','aug_w'):values[key]=ref[key]
  result[method,None]=values
  np.savez(OUT/f'{method}_data.npz',**values)
 return result

def run():
 prepare();verify();torch.set_num_threads(4);alignment_selfcheck();head=load_head();Original=head.LegPool;data=datasets();trace=[];snapshots=[];checks=[];selected=[];hashes={};reproduced=[];cost=[];params=[]
 def factory(dim):
  def make(two_queries):
   h=Original(False)
   if dim!=129:h.proj=nn.Linear(dim,32)
   return h
  return make
 head.OUT=OUT;head.record=lambda p:hashes.update({str(Path(p).resolve()):sha(p)})
 if (OUT/'validation_lock.json').exists():lock=read(OUT/'validation_lock.json');selected=lock['selections'];hashes=lock['head_hashes']
 else:
  for method in ('separate',*METHODS):
   dim=385 if method=='concat' else 129;head.LegPool=factory(dim)
   for seed in SEEDS:
    a=data[method,seed if method=='separate' else None];flat=a['base'].reshape(-1,dim);mu=flat.mean(0);sd=flat.std(0)+1e-6
    for suffix in ('plain','fixed5'):
     state('training_heads',method=method,seed=seed,suffix=suffix,completed=len(selected),total=24);x,y,w=(a['base'],a['y'],np.ones(473)) if suffix=='plain' else (a['aug_x'],a['aug_y'],a['aug_w']);before=time.perf_counter()
     row=head.fit(x,y,w,a['vx'],a['vy'],mu,sd,seed,method,suffix,'f10',sha(OUT/'input_manifest.json'),trace,snapshots,checks);row.update(method=method,input_dim=dim,primary=method=='separate' or seed==42);selected.append(row);cost.append(dict(method=method,seed=seed,suffix=suffix,seconds=time.perf_counter()-before));params.append(dict(method=method,seed=seed,suffix=suffix,parameters=sum(p.numel() for p in factory(dim)(False).parameters())))
     if method=='separate':
      old=torch.load(PARENT/f'OObest_{suffix}_f10_s{seed}.pt',weights_only=True,map_location='cpu');now=torch.load(row['path'],weights_only=True,map_location='cpu');assert all(torch.equal(v,old['state'][k]) for k,v in now['state'].items());np.testing.assert_array_equal(now['mu'],old['mu']);np.testing.assert_array_equal(now['sd'],old['sd']);ref=next(r for r in read(PARENT/'validation_lock.json')['selections'] if r['family']=='OObest' and r['suffix']==suffix and r['encoder_seed']==seed);assert row['step']==ref['step'];reproduced.append(dict(seed=seed,suffix=suffix,parameter_error=0,step=row['step']))
  assert len(selected)==24 and len(trace)==2400
  for name,rows in [('training_loss',trace),('parameter_snapshots',snapshots),('loss_checks',checks),('parent_head_reproduction',reproduced),('training_cost',cost),('parameter_counts',params)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
  write(OUT/'validation_lock.json',dict(selections=selected,head_hashes=hashes,manifest_sha256=sha(OUT/'input_manifest.json'),selection='each head minimum original123 validation BCE; no method/initialization selected on test'))
 # No test head forward is performed until all 24 heads have been locked.
 assert len(selected)==24;state('predicting_locked_heads');dates={k:pd.DatetimeIndex(v) for k,v in read(ROOT/'outputs/bce_old_roster_vectors_v1/dates.json').items()};members={phase:{} for phase in ('train','validation','test')};targets={}
 for r in selected:
  assert sha(r['path'])==hashes[str(Path(r['path']).resolve())];cp=torch.load(r['path'],weights_only=True,map_location='cpu');h=factory(r['input_dim'])(False).eval();h.load_state_dict(cp['state']);a=data[r['method'],r['encoder_seed'] if r['method']=='separate' else None];name=r['arm']+'_s'+str(r['encoder_seed'])
  for phase,key in [('train','base'),('validation','vx'),('test','hx')]:
   with torch.no_grad():members[phase][name]=h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
  targets['train']=a['y']>0;targets['validation']=a['vy']>0
 signals={}
 for phase in members:
  values={}
  for suffix in ('plain','fixed5'):
   values['separate_'+suffix]=np.mean([members[phase][f'separate_{suffix}_f10_s{s}'] for s in SEEDS],axis=0)
   for method in METHODS:
    for seed in SEEDS:values[f'{method}_{suffix}_s{seed}']=members[phase][f'{method}_{suffix}_f10_s{seed}']
  signals[phase]=pd.DataFrame(values,index=dates[phase]).rename_axis('date');signals[phase].to_csv(OUT/f'{phase}_logits.csv');pd.DataFrame(members[phase],index=dates[phase]).rename_axis('date').to_csv(OUT/f'{phase}_member_logits.csv')
 from replay_equal_weight_model_books import legacy_inputs,locked_history
 d,dd,_,gaps,*_=legacy_inputs();targets['test']=gaps[dd.get_indexer(dates['test'])]>0;diag=[]
 for phase,frame in signals.items():
  y=targets[phase]
  for arm in frame:
   z=frame[arm].to_numpy();p=1/(1+np.exp(-z));pred=z>0;diag.append(dict(phase=phase,arm=arm,n=len(y),accuracy=float((pred==y).mean()),balanced_accuracy=float(.5*(pred[y].mean()+(~pred[~y]).mean())),bce=float(np.mean(np.logaddexp(0,z)-y*z)),brier=float(np.mean((p-y)**2))))
 pd.DataFrame(diag).to_csv(OUT/'prediction_diagnostics.csv',index=False)
 state('replaying',signals=20);frame,schedule,_=locked_history();schedule=schedule.loc[schedule.date.isin(dates['test'])];scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dd.get_loc(day)])) for day in dates['test']],ignore_index=True);source=frame.loc[frame.date.isin(dates['test'])].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
 engine=runpy.run_path(str(ROOT/'outputs/bce_equiv_init_v1/run.py'))['replay'];m,w=engine(source,schedule,signals['test']);assert len(m)==80 and len(w)==23600;np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
 parent=pd.read_parquet(PARENT/'weekly.parquet')
 for suffix in ('plain','fixed5'):
  a=w.loc[w.arm.eq('separate_'+suffix)];b=parent.loc[parent.arm.eq('OObest_'+suffix+'_f10')];q=a.merge(b,on=['date','rule','fee'],validate='one_to_one');assert len(q)==1180
  for col in ('net','gross_ret','trading_cost','borrow_cost','turnover','long_net','short_net'):np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
 m.to_csv(OUT/'metrics.csv',index=False);w.to_parquet(OUT/'weekly.parquet',index=False);years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in m.itertuples():
  q=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');x=q.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)];np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),q.long_net.mean()*1e4,q.short_net.mean()*1e4],[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 from replay_kit_risk import paired
 contrasts=[];changes=[]
 for arm in signals['test']:
  if arm.startswith('separate'):continue
  suffix='fixed5' if 'fixed5' in arm else 'plain';control='separate_'+suffix;mask=(signals['test'][arm]>0)!=(signals['test'][control]>0);changes.append(dict(arm=arm,control=control,changed_weeks=int(mask.sum()),changed_dates='|'.join(dates['test'][mask].strftime('%Y-%m-%d'))))
  for rule in ('wide','full'):
   for fee in (10,30):
    a=w.loc[w.arm.eq(arm)&w.rule.eq(rule)&w.fee.eq(fee)].sort_values('date');b=w.loc[w.arm.eq(control)&w.rule.eq(rule)&w.fee.eq(fee)].sort_values('date');contrasts.append(dict(arm=arm,control=control,rule=rule,fee=fee,**paired(a.net.to_numpy(),b.net.to_numpy())))
 pd.DataFrame(contrasts).to_csv(OUT/'paired.csv',index=False);pd.DataFrame(changes).to_csv(OUT/'directions.csv',index=False);yearly=[]
 for key,q in w.assign(year=w.date.dt.year).groupby(['arm','rule','fee','year']):
  x=q.sort_values('date').net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)];yearly.append(dict(zip(['arm','rule','fee','year'],key))|dict(weeks=len(q),net_return=float(nav[-1]-1),max_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),sharpe=float(x.mean()/x.std(ddof=1)*np.sqrt(52))))
 pd.DataFrame(yearly).to_csv(OUT/'yearly.csv',index=False);verify();write(OUT/'complete.json',dict(status='complete',heads=24,head_training_rows=2400,test_signals=20,metric_rows=80,weekly_rows=23600,lock_sha256=sha(OUT/'validation_lock.json'),metric_sha256=sha(OUT/'metrics.csv')));state('complete',result=read(OUT/'complete.json'))

if __name__=='__main__':
 try:
  with threadpool_limits(limits=4):run()
 except BaseException as e:state('failed',error=repr(e));raise
