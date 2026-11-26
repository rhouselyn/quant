"""Per-seed best neighborhood; freeze validation selection before diagnostic tests."""
import argparse,shutil,time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import run_bce_backbone_factor as q
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_best_neighborhood_v1';SRC=OUT/'source';PREV=ROOT/'outputs/bce_local_updates_v1';PARENT=ROOT/'outputs/bce_backbone_factor_v1'
q.OUT,q.SRC,q.DEPENDENCIES=OUT,SRC,('p6_linear_short_ranknet_v1',)
read,write,sha=q.read,q.write,q.sha
CENTERS={42:144,43:96,44:288};DELTAS=range(-12,13)
def verify():
 m=read(OUT/'input_manifest.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(SRC/p)==h,p

def prepare():
 if (OUT/'input_manifest.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True);shutil.copytree(PREV/'source',SRC,dirs_exist_ok=True)
 f=SRC/'scripts/finish_bce_week_components.py';s=f.read_text(encoding='utf8').replace('len(checks)==900','len(checks)==225').replace('models=300,full_forward_checks=900','models=75,full_forward_checks=225').replace('len(selected)==600 and len(trace)==60000','len(selected)==150 and len(trace)==15000').replace('Locked all 600 heads','Locked all 150 heads');f.write_text(s,encoding='utf8')
 shutil.copyfile(ROOT/'scripts/run_bce_best_neighborhood.py',SRC/'scripts/run_bce_best_neighborhood.py')
 write(OUT/'backbone_dates.json',read(PREV/'backbone_dates.json'))
 from factor_week_schedule import plan_for
 with np.load(PARENT/'shared_inputs.npz') as a:dates=pd.DatetimeIndex(a['dates'])
 ids=dates.get_indexer(pd.DatetimeIndex(read(OUT/'backbone_dates.json')['BASE']))
 for seed,center in CENTERS.items():
  plan=plan_for(ids,seed);end=center+12;ends=sorted(set(range(48,end+1,48))|set(range(center-12,end+1)));segments=[];start=0
  for probe,stop in enumerate(ends,1):segments.append(dict(probe=probe,start_step=start,end_step=stop,batches=plan['batches'][start:stop],native_epoch=None,matched_stage=None));start=stop
  assert center in ends and all(len(b)>0 for b in plan['batches'][:end]);plan.update(segments=segments,total_updates=end,batches=plan['batches'][:end],batch_origins=plan['batch_origins'][:end]);write(OUT/f'plans/BASE_s{seed}.json',plan)
  cfg=yaml.safe_load((PREV/f'configs/BASE_s{seed}.yaml').read_text(encoding='utf8'));cfg.update(factor_dates_path=str(OUT/'backbone_dates.json'),factor_schedule_path=str(OUT/f'plans/BASE_s{seed}.json'),epochs=len(segments));p=OUT/f'configs/BASE_s{seed}.yaml';p.parent.mkdir(exist_ok=True);p.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
 shutil.copyfile(OUT/'configs/BASE_s42.yaml',OUT/'configs/DROP_s42.yaml') # Same CPU toy self-check adapter; not a fourth trajectory.
 inputs=dict(read(PREV/'input_manifest.json')['files']);protocol=ROOT/'docs/research_20261123_bce_best_neighborhood_protocol.md'
 for p in [protocol,OUT/'backbone_dates.json',*OUT.glob('plans/*.json'),*OUT.glob('configs/*.yaml'),*[PARENT/f'OO best_s{seed}_data.npz'.replace('OO best','OObest') for seed in CENTERS]]:inputs[str(p.resolve())]=sha(p)
 write(OUT/'input_manifest.json',dict(files=inputs,source={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py')},centers=CENTERS,offsets=list(DELTAS),head_fits=150))
 verify();q.state('prepared',trajectories=3,heads=150)

def train(seed):
 import train_bce_week_components as t
 t.train_one(OUT,'BASE',seed);plan=read(OUT/f'plans/BASE_s{seed}.json');checks=[]
 for s in plan['segments']:
  step=s['end_step']
  if step%48:continue
  a=torch.load(OUT/f"trajectories/BASE_s{seed}/epoch_{s['probe']}.pt",weights_only=True,map_location='cpu');ref=PARENT/f'runs/OO_s{seed}/epoch_{step//48}.pt';b=torch.load(ref,weights_only=True,map_location='cpu');assert all(torch.equal(a[k],b[k]) for k in a),(seed,step);checks.append(dict(step=step,error=0,reference=str(ref)))
 assert CENTERS[seed] in [r['step'] for r in checks];write(OUT/f'trajectories/BASE_s{seed}/prefix_reproduction.json',checks)

def inventory(batch):
 rows=[]
 for delta in DELTAS:
  for seed,center in CENTERS.items():
   step=center+delta;plan=read(OUT/f'plans/BASE_s{seed}.json');probe=next(s['probe'] for s in plan['segments'] if s['end_step']==step);cp=OUT/f'trajectories/BASE_s{seed}/epoch_{probe}.pt';family=f'offset{delta+12:02d}';reuse=delta==0
   rows.append(dict(case='scan',kind='BASE',seed=seed,policy=str(delta),family=family,updates=step,checkpoint=str(cp),checkpoint_sha256=sha(cp),model_config=str(OUT/f'configs/BASE_s{seed}.yaml'),data_path=str(PARENT/f'OObest_s{seed}_data.npz') if reuse else str(OUT/f'{family}_s{seed}_data.npz'),reused_parent_vectors=reuse))
 assert len(rows)==75;write(OUT/'backbone_lock.json',dict(models=rows));return rows

def finish():
 import finish_bce_week_components as f
 f.train_heads(OUT);torch.set_num_threads(4);lock=read(OUT/'validation_lock.json');models=read(OUT/'backbone_lock.json')['models'];lookup={(r['family'],r['seed']):r for r in models};val={};test={};targets=None
 for row in lock['selections']:
  cp=torch.load(row['path'],weights_only=True,map_location='cpu');item=lookup[row['family'],row['encoder_seed']];delta=int(item['policy']);seed=row['encoder_seed'];suffix=row['suffix'];h=f.LegPool(False).eval();h.load_state_dict(cp['state'])
  if delta==0:
   old=torch.load(PARENT/f'OObest_{suffix}_f10_s{seed}.pt',weights_only=True,map_location='cpu');np.testing.assert_array_equal(cp['mu'],old['mu']);np.testing.assert_array_equal(cp['sd'],old['sd']);assert all(torch.equal(v,old['state'][k]) for k,v in cp['state'].items()),('center head mismatch',seed,suffix)
  with np.load(item['data_path']) as a:
   with torch.no_grad():val[seed,delta,suffix]=h((torch.from_numpy(a['vx'])-cp['mu'])/cp['sd']).flatten().numpy()
   y=a['vy']>0
   if targets is None:targets=y
   else:np.testing.assert_array_equal(targets,y)
 curves=[];chosen=[]
 for suffix in ('plain','fixed5'):
  for delta in DELTAS:
   z=np.mean([val[seed,delta,suffix] for seed in CENTERS],axis=0);curves.append(dict(suffix=suffix,delta=delta,validation_bce=float(np.mean(np.logaddexp(0,z)-targets*z)),changed_vs_center=int(((z>0)!=(np.mean([val[s,0,suffix] for s in CENTERS],axis=0)>0)).sum())))
  g=[r for r in curves if r['suffix']==suffix];minimum=min(r['validation_bce'] for r in g);chosen.append(next(r for r in g if r['validation_bce']<=minimum+1e-12))
 pd.DataFrame(curves).to_csv(OUT/'validation_curve.csv',index=False);selection=OUT/'scan_selection_lock.json';payload=dict(chosen=chosen,head_lock_sha256=sha(OUT/'validation_lock.json'),rule='minimum ensemble validation BCE, joint relative offset, earliest tie1e-12')
 if selection.exists():assert read(selection)==payload
 else:write(selection,payload)
 # All neighborhood test points are authorized diagnostics after the fixed selection lock.
 for row in lock['selections']:
  cp=torch.load(row['path'],weights_only=True,map_location='cpu');item=lookup[row['family'],row['encoder_seed']];h=f.LegPool(False).eval();h.load_state_dict(cp['state'])
  with np.load(item['data_path']) as a:
   with torch.no_grad():test[row['encoder_seed'],int(item['policy']),row['suffix']]=h((torch.from_numpy(a['hx'])-cp['mu'])/cp['sd']).flatten().numpy()
 configs=[(f'joint_{d+12:02d}',(d,d,d)) for d in DELTAS]
 for j,seed in enumerate(CENTERS):
  for delta in DELTAS:
   if delta==0:continue
   offsets=[0,0,0];offsets[j]=delta;configs.append((f'only{seed}_{delta+12:02d}',tuple(offsets)))
 assert len(configs)==97 and len(set(v for _,v in configs))==97
 signals={};validsignals={};info=[]
 for name,offsets in configs:
  for suffix in ('plain','fixed5'):
   arm=name+'_'+suffix;signals[arm]=np.mean([test[seed,delta,suffix] for seed,delta in zip(CENTERS,offsets)],axis=0);validsignals[arm]=np.mean([val[seed,delta,suffix] for seed,delta in zip(CENTERS,offsets)],axis=0)
   info.append(dict(arm=arm,axis='joint' if name.startswith('joint') else name.split('_')[0],offset42=offsets[0],offset43=offsets[1],offset44=offsets[2],suffix=suffix,validation_selected=name.startswith('joint') and offsets[0]==next(r['delta'] for r in chosen if r['suffix']==suffix)))
 days=pd.DatetimeIndex(lock['dates']['test']);reference=pd.read_csv(ROOT/'outputs/bce_b0_best_v1/test_logits.csv',parse_dates=['date']).set_index('date').loc[days]
 for suffix in ('plain','fixed5'):
  signals['refold_'+suffix]=reference['old_'+suffix].to_numpy();np.testing.assert_allclose(signals['joint_12_'+suffix],signals['refold_'+suffix],atol=2e-6,rtol=0);write(OUT/f'center_prediction_check_{suffix}.json',dict(max_logit_error=float(np.abs(signals['joint_12_'+suffix]-signals['refold_'+suffix]).max()),changed_directions=int(((signals['joint_12_'+suffix]>0)!=(signals['refold_'+suffix]>0)).sum()),tolerance=2e-6));np.testing.assert_array_equal(signals['joint_12_'+suffix]>0,signals['refold_'+suffix]>0)
 pd.DataFrame(info).to_csv(OUT/'diagnostic_configurations.csv',index=False)
 sig=pd.DataFrame(signals,index=days).rename_axis('date');sig.to_csv(OUT/'test_logits.csv');pd.DataFrame(validsignals,index=pd.DatetimeIndex(lock['dates']['validation'])).rename_axis('date').to_csv(OUT/'validation_logits.csv')
 directions=[]
 for r in info:
  arm=r['arm'];control='refold_'+r['suffix'];mask=(sig[arm]>0)!=(sig[control]>0);directions.append(dict(arm=arm,changed_weeks=int(mask.sum()),changed_dates='|'.join(days[mask].strftime('%Y-%m-%d'))))
 pd.DataFrame(directions).to_csv(OUT/'test_direction_changes.csv',index=False)
 d,dates,_,gaps,*_=f.legacy_inputs();y=gaps[dates.get_indexer(days)]>0;pd.DataFrame([dict(arm=arm,**f.DIAG(sig[arm].to_numpy(),y)) for arm in sig]).to_csv(OUT/'test_diagnostics.csv',index=False)
 frame,schedule,_=f.locked_history();schedule=schedule.loc[schedule.date.isin(days)];scores=pd.concat([pd.DataFrame(dict(date=day,symbol=d['symbols'],score_long=d['score'][dates.get_loc(day)])) for day in days],ignore_index=True);source=frame.loc[frame.date.isin(days)].merge(scores,on=['date','symbol'],validate='one_to_one');source['score_short']=source.score_long
 m,w=f.REPLAY(source,schedule,sig);assert len(m)==784 and len(w)==231280;np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0)
 parent=pd.read_parquet(PREV/'weekly.parquet')
 for suffix in ('plain','fixed5'):
  for arm in ('refold_'+suffix,'joint_12_'+suffix):
   z=w[w.arm.eq(arm)].merge(parent[parent.arm.eq('refold_'+suffix)],on=['rule','fee','date'],validate='one_to_one');assert len(z)==1180
   for col in ('net','gross_ret','trading_cost','borrow_cost','long_net','short_net'):np.testing.assert_allclose(z[col+'_x'],z[col+'_y'],atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in m.itertuples():
  g=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');x=g.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)];np.testing.assert_allclose([nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean()],[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg],atol=1e-12,rtol=0)
 m.to_csv(OUT/'metrics.csv',index=False);w.to_parquet(OUT/'weekly.parquet',index=False)
 yearly=[]
 for key,g in w.assign(year=w.date.dt.year).groupby(['arm','rule','fee','year']):
  x=g.sort_values('date').net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)];yearly.append(dict(zip(['arm','rule','fee','year'],key))|dict(weeks=len(g),net_return=float(nav[-1]-1),max_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),sharpe=float(x.mean()/x.std(ddof=1)*np.sqrt(52))))
 pd.DataFrame(yearly).to_csv(OUT/'yearly.csv',index=False)
 summary=[];details=m.merge(pd.DataFrame(info),on='arm',validate='many_to_one')
 for (axis,suffix,rule,fee),g in details.groupby(['axis','suffix','rule','fee']):
  for radius in (1,3,6,12):
   subset=g.loc[g[['offset42','offset43','offset44']].abs().max(axis=1).le(radius)];ref=m.loc[m.arm.eq('refold_'+suffix)&m.rule.eq(rule)&m.fee.eq(fee)].iloc[0];values=subset.annual_calendar
   summary.append(dict(axis=axis,suffix=suffix,rule=rule,fee=fee,radius=radius,n=len(subset),median_annual=float(values.median()),min_annual=float(values.min()),max_annual=float(values.max()),fraction_below_center_2pp=float((values<ref.annual_calendar-.02).mean()),fraction_below_center_5pp=float((values<ref.annual_calendar-.05).mean())))
 pd.DataFrame(summary).to_csv(OUT/'stability_summary.csv',index=False)
 write(OUT/'complete.json',dict(status='complete',trajectories=3,backbone_updates=564,representations=75,head_fits=150,test_signals=196,metrics=784,weekly_rows=231280,selection_sha256=sha(selection),metrics_sha256=sha(OUT/'metrics.csv')))

def run():
 with q.exclusive(OUT/'supervisor.lock'):
  q.wait_predecessors();verify()
  with q.exclusive(ROOT/'outputs/dataset_v2/gpu.lock',wait=True):
   for seed in CENTERS:
    while shutil.disk_usage(ROOT).free<3*1024**3:q.state('waiting_disk');time.sleep(30)
    q.state('training',seed=seed);q.worker('run_bce_best_neighborhood.py','--mode','train','--seed',seed,log=OUT/f'BASE_s{seed}.log')
   q.state('encoding',representations=75);q.worker('run_bce_best_neighborhood.py','--mode','encode',log=OUT/'encode.log')
  q.state('training_heads',heads=150);q.worker('run_bce_best_neighborhood.py','--mode','finish',log=OUT/'finish.log');verify();q.state('complete',result=read(OUT/'complete.json'))

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','check','run','train','encode','finish'],required=True);p.add_argument('--seed',type=int,choices=list(CENTERS));a=p.parse_args()
 if a.mode=='prepare':prepare();return
 verify()
 if a.mode=='check':
  import train_bce_week_components as t;t.cpu_checks(OUT);return
 if a.mode=='train':train(a.seed)
 elif a.mode=='encode':
  import finish_bce_week_components as f;f.policy_inventory=inventory;f.encode(OUT)
 elif a.mode=='finish':finish()
 else:
  assert read(OUT/'cpu_selfcheck.json')['status']=='passed'
  try:run()
  except BaseException as e:q.state('failed',error=repr(e));raise
if __name__=='__main__':main()
