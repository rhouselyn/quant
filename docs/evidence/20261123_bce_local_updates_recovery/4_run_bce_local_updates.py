"""Frozen local-update scan; validation selection precedes test predictions."""
import argparse,json,os,shutil,sys,subprocess,time,runpy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import run_bce_backbone_factor as q
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_local_updates_v1';SRC=OUT/'source';PARENT=ROOT/'outputs/bce_week_components_v1'
q.OUT,q.SRC,q.DEPENDENCIES=OUT,SRC,('p6_muon_linear_seeds_v1',)
read,write,sha=q.read,q.write,q.sha
KINDS=('BASE','DROP','ADD','BOTH');GRID=range(132,157)

def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(SRC/p)==h,p

def prepare():
 if (OUT/'input_manifest.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True);shutil.copytree(PARENT/'source',SRC,dirs_exist_ok=True)
 # Only cardinality guards change in the reused encoder/head pipeline.
 f=SRC/'scripts/finish_bce_week_components.py';s=f.read_text(encoding='utf8').replace('assert len(checks)==144','assert len(checks)==900').replace('len(selected)==96 and len(trace)==9600','len(selected)==600 and len(trace)==60000').replace('models=48,full_forward_checks=144','models=300,full_forward_checks=900').replace('Locked all 96 heads','Locked all 600 heads');f.write_text(s,encoding='utf8')
 shutil.copyfile(ROOT/'scripts/run_bce_local_updates.py',SRC/'scripts/run_bce_local_updates.py')
 write(OUT/'backbone_dates.json',read(PARENT/'backbone_dates.json'))
 with np.load(ROOT/'outputs/bce_backbone_factor_v1/shared_inputs.npz') as a:dates=pd.DatetimeIndex(a['dates'])
 from factor_week_schedule import plan_for
 for kind in KINDS:
  for seed in (42,43,44):
   cfg=yaml.safe_load((PARENT/f'configs/{"DROP" if kind=="BASE" else kind}_s{seed}.yaml').read_text(encoding='utf8'))
   ids=dates.get_indexer(pd.DatetimeIndex(read(OUT/'backbone_dates.json')[kind]));plan=plan_for(ids,seed)
   ends=[48,96,*GRID];start=0;segments=[]
   for probe,end in enumerate(ends,1):segments.append(dict(probe=probe,start_step=start,end_step=end,batches=plan['batches'][start:end],native_epoch=None,matched_stage=None));start=end
   plan.update(segments=segments,total_updates=156,batches=plan['batches'][:156],batch_origins=plan['batch_origins'][:156])
   assert np.array_equal(np.concatenate(plan['batches'][:plan['batches_per_native_pass']]),np.random.default_rng(seed).permutation(ids))
   write(OUT/f'plans/{kind}_s{seed}.json',plan)
   cfg.update(factor_week_recipe=kind,factor_dates_path=str(OUT/'backbone_dates.json'),factor_schedule_path=str(OUT/f'plans/{kind}_s{seed}.json'),epochs=len(segments))
   p=OUT/f'configs/{kind}_s{seed}.yaml';p.parent.mkdir(exist_ok=True);p.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
 inputs={**read(PARENT/'input_manifest.json')['files'],str(ROOT/'docs/research_20261121_bce_local_updates_protocol.md'):sha(ROOT/'docs/research_20261121_bce_local_updates_protocol.md')}
 for p in [OUT/'backbone_dates.json',*OUT.glob('plans/*.json'),*OUT.glob('configs/*.yaml')]:inputs[str(p.resolve())]=sha(p)
 write(OUT/'input_manifest.json',dict(files=inputs,source={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py')},grid=list(GRID),heads=600))
 verify();q.state('prepared',trajectories=12,heads=600)

def inventory(batch):
 rows=[]
 for kind in KINDS:
  for step in GRID:
   for seed in (42,43,44):
    plan=read(OUT/f'plans/{kind}_s{seed}.json');probe=next(s['probe'] for s in plan['segments'] if s['end_step']==step);cp=OUT/f'trajectories/{kind}_s{seed}/epoch_{probe}.pt';family=f'{kind}u{step}'
    rows.append(dict(case='scan',kind=kind,budget='scan',seed=seed,policy=str(step),family=family,phase=step,updates=step,checkpoint=str(cp),checkpoint_sha256=sha(cp),model_config=str(OUT/f'configs/{kind}_s{seed}.yaml'),data_path=str(OUT/f'{family}_s{seed}_data.npz'),reused_parent_vectors=False))
 assert len(rows)==300;write(OUT/'backbone_lock.json',dict(models=rows));return rows

def train(kind,seed):
 import train_bce_week_components as t
 t.train_one(OUT,kind,seed)
 plan=read(OUT/f'plans/{kind}_s{seed}.json');checks=[]
 if kind=='BASE':
  refs=[(144,ROOT/f'outputs/bce_backbone_factor_v1/runs/OO_s{seed}/epoch_3.pt')]
 else:
  old=read(PARENT/f'plans/{kind}_s{seed}.json');refs=[(s['end_step'],PARENT/f"trajectories/{kind}_s{seed}/epoch_{s['probe']}.pt") for s in old['segments'] if s['end_step'] in {v['end_step'] for v in plan['segments']}]
 for step,ref in refs:
  probe=next(s['probe'] for s in plan['segments'] if s['end_step']==step);a=torch.load(OUT/f'trajectories/{kind}_s{seed}/epoch_{probe}.pt',weights_only=True,map_location='cpu');b=torch.load(ref,weights_only=True,map_location='cpu');assert all(torch.equal(a[k],b[k]) for k in a),(kind,seed,step)
  checks.append(dict(step=step,reference=str(ref),parameter_error=0))
 write(OUT/f'trajectories/{kind}_s{seed}/prefix_reproduction.json',checks)

def finish():
 import finish_bce_week_components as f
 f.train_heads(OUT);torch.set_num_threads(4)
 lock=read(OUT/'validation_lock.json');models=read(OUT/'backbone_lock.json')['models'];lookup={(r['family'],r['seed']):r for r in models};selection=OUT/'scan_selection_lock.json'
 def predict(row,key):
  cp=torch.load(row['path'],weights_only=True,map_location='cpu');h=f.LegPool(False).eval();h.load_state_dict(cp['state']);item=lookup[row['family'],row['encoder_seed']]
  with np.load(item['data_path']) as a:
   with torch.no_grad():v=h((torch.from_numpy(a[key])-cp['mu'])/cp['sd']).flatten().numpy()
   y=a['vy']>0
  return v,y
 curves=[];valsignals={}
 for kind in KINDS:
  for step in GRID:
   for suffix in ('plain','fixed5'):
    rows=[r for r in lock['selections'] if r['family']==f'{kind}u{step}' and r['suffix']==suffix];assert len(rows)==3
    parts=[predict(r,'vx') for r in rows];v=np.mean([a[0] for a in parts],axis=0);y=parts[0][1];loss=float(np.mean(np.logaddexp(0,v)-y*v));arm=rows[0]['arm'];valsignals[arm]=v
    curves.append(dict(kind=kind,updates=step,suffix=suffix,arm=arm,validation_bce=loss,validation_long_weeks=int((v>0).sum())))
 curve=pd.DataFrame(curves);changes=[]
 for (kind,suffix),g in curve.groupby(['kind','suffix']):
  previous=None
  for row in g.sort_values('updates').itertuples():
   direction=valsignals[row.arm]>0
   changes.append(dict(arm=row.arm,changed_vs_previous_update=None if previous is None else int((direction!=previous).sum())))
   previous=direction
 curve=curve.merge(pd.DataFrame(changes),on='arm',validate='one_to_one');curve.to_csv(OUT/'validation_curve.csv',index=False)
 pd.DataFrame(valsignals,index=pd.DatetimeIndex(lock['dates']['validation'])).rename_axis('date').to_csv(OUT/'validation_logits.csv');chosen=[]
 for (kind,suffix),g in curve.groupby(['kind','suffix']):
  best=g.validation_bce.min();row=g.loc[g.validation_bce.le(best+1e-12)].sort_values('updates').iloc[0];chosen.append(row.to_dict())
 if selection.exists():assert read(selection)['chosen']==chosen
 else:write(selection,dict(chosen=chosen,rule='minimum ensemble validation BCE; earliest update tie 1e-12',head_lock_sha256=sha(OUT/'validation_lock.json')))
 # No test forward is executed above this immutable selection lock.
 signals={};diagnostics=[]
 for row in chosen:
  rows=[r for r in lock['selections'] if r['arm']==row['arm']];signals[row['arm']]=np.mean([predict(r,'hx')[0] for r in rows],axis=0)
 days=pd.DatetimeIndex(lock['dates']['test']);reference=pd.read_csv(ROOT/'outputs/bce_b0_best_v1/test_logits.csv',parse_dates=['date']).set_index('date').loc[days]
 for suffix in ('plain','fixed5'):signals['refold_'+suffix]=reference['old_'+suffix].to_numpy()
 signals=pd.DataFrame(signals,index=days).rename_axis('date');signals.to_csv(OUT/'test_logits.csv')
 d,dates,_,gaps,*_=f.legacy_inputs();y=gaps[dates.get_indexer(days)]>0
 for arm in signals:diagnostics.append(dict(arm=arm,**f.DIAG(signals[arm].to_numpy(),y)))
 pd.DataFrame(diagnostics).to_csv(OUT/'test_diagnostics.csv',index=False)
 frame,schedule,_=f.locked_history();schedule=schedule.loc[schedule.date.isin(days)];scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dates.get_loc(day)])) for day in days],ignore_index=True);source=frame.loc[frame.date.isin(days)].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
 m,w=f.REPLAY(source,schedule,signals);assert len(m)==40 and len(w)==11800
 np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
 ref=pd.read_parquet(PARENT/'weekly.parquet')
 for suffix in ('plain','fixed5'):
  a=w[w.arm.eq('refold_'+suffix)];b=ref[ref.arm.eq('refold_'+suffix)];z=a.merge(b,on=['date','rule','fee'],validate='one_to_one');assert len(z)==1180;np.testing.assert_allclose(z.net_x,z.net_y,atol=1e-12,rtol=0)
 m.to_csv(OUT/'metrics.csv',index=False);w.to_parquet(OUT/'weekly.parquet',index=False)
 yearly=[]
 for key,g in w.assign(year=w.date.dt.year).groupby(['arm','rule','fee','year']):
  r=g.sort_values('date').net.to_numpy();nav=np.r_[1.,np.cumprod(1+r)];yearly.append(dict(zip(['arm','rule','fee','year'],key))|dict(return_net=float(nav[-1]-1),max_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav)))))
 pd.DataFrame(yearly).to_csv(OUT/'yearly.csv',index=False)
 write(OUT/'complete.json',dict(status='complete',new_trajectories=12,backbone_updates=1872,representations=300,head_fits=600,selected_signals=8,metrics=40,weekly_rows=11800,selection_sha256=sha(selection),metrics_sha256=sha(OUT/'metrics.csv')))

def run():
 with q.exclusive(OUT/'supervisor.lock'):
  q.wait_predecessors();verify()
  with q.exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
   for seed in (42,43,44):
    for kind in KINDS:
     while shutil.disk_usage(ROOT).free<3*1024**3:q.state('waiting_disk');time.sleep(30)
     q.state('training',kind=kind,seed=seed);q.worker('run_bce_local_updates.py','--mode','train','--kind',kind,'--seed',seed,log=OUT/f'{kind}_s{seed}.log')
   q.state('encoding',representations=300);q.worker('run_bce_local_updates.py','--mode','encode',log=OUT/'encode.log')
  q.state('training_heads',heads=600);q.worker('run_bce_local_updates.py','--mode','finish',log=OUT/'finish.log');verify();q.state('complete',result=read(OUT/'complete.json'))

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','check','run','train','encode','finish'],required=True);p.add_argument('--kind',choices=KINDS);p.add_argument('--seed',type=int);a=p.parse_args()
 if a.mode=='prepare':prepare();return
 verify()
 if a.mode=='check':
  import train_bce_week_components as t;t.cpu_checks(OUT);return
 if a.mode=='train':train(a.kind,a.seed)
 elif a.mode=='encode':
  import finish_bce_week_components as f;f.policy_inventory=inventory;f.encode(OUT)
 elif a.mode=='finish':finish()
 else:
  assert read(OUT/'cpu_selfcheck.json')['status']=='passed'
  try:run()
  except BaseException as e:q.state('failed',error=repr(e));raise
if __name__=='__main__':main()
