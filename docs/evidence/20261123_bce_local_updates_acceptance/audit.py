from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import torch
from attention_followup import LegPool
ROOT=Path.cwd();OUT=ROOT/'outputs/bce_local_updates_v1';HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 torch.set_num_threads(4);m=read(OUT/'input_manifest.json');done=read(OUT/'complete.json')
 for p,h in m['files'].items():assert sha(p)==h,p
 for p,h in m['source'].items():assert sha(OUT/'source'/p)==h,p
 assert sha(OUT/'metrics.csv')==done['metrics_sha256'] and sha(OUT/'scan_selection_lock.json')==done['selection_sha256']
 lock=read(OUT/'validation_lock.json');assert len(lock['selections'])==600
 assert sha(OUT/'validation_lock.json')==read(OUT/'scan_selection_lock.json')['head_lock_sha256']
 trace=pd.read_csv(OUT/'training_loss.csv');snap=pd.read_csv(OUT/'parameter_snapshots.csv');assert len(trace)==60000
 curves=pd.read_csv(OUT/'validation_curve.csv');val=pd.read_csv(OUT/'validation_logits.csv').set_index('date');assert val.shape==(123,200)
 models=read(OUT/'backbone_lock.json')['models'];assert len(models)==300
 lookup={(r['family'],r['seed']):r for r in models};parts={};target=None
 for i,r in enumerate(lock['selections']):
  cp=torch.load(r['path'],weights_only=True,map_location='cpu');assert sha(r['path'])==lock['head_hashes'][str(Path(r['path']).resolve())]
  g=trace.loc[trace.arm.eq(r['arm'])&trace.head_seed.eq(r['encoder_seed'])];assert len(g)==100 and int(g.loc[g.val_bce.idxmin(),'step'])==r['step']
  s=snap.loc[snap.arm.eq(r['arm'])&snap.seed.eq(r['encoder_seed'])].set_index('step');assert s.at[10,'projection_sha256']==s.at[100,'projection_sha256']
  item=lookup[r['family'],r['encoder_seed']]
  with np.load(item['data_path']) as a:
   h=LegPool(False).eval();h.load_state_dict(cp['state'])
   with torch.no_grad():z=h((torch.from_numpy(a['vx'])-cp['mu'])/cp['sd']).flatten().numpy()
   y=a['vy']>0
  if target is None:target=y
  else:np.testing.assert_array_equal(target,y)
  bce=np.mean(np.logaddexp(0,z)-y*z);np.testing.assert_allclose(bce,r['val_bce'],atol=2e-6,rtol=0);parts.setdefault(r['arm'],[]).append(z)
  if i%150==0:print('Audited heads',i+1,600,flush=True)
 for arm,values in parts.items():np.testing.assert_allclose(np.mean(values,axis=0),val[arm],atol=1e-7,rtol=0)
 for r in curves.itertuples():
  z=val[r.arm].to_numpy(dtype=np.float32);np.testing.assert_allclose(np.mean(np.logaddexp(0,z)-target*z),r.validation_bce,atol=1e-7,rtol=0)
 chosen=read(OUT/'scan_selection_lock.json')['chosen'];near=[]
 for r in chosen:
  g=curves.loc[curves.kind.eq(r['kind'])&curves.suffix.eq(r['suffix'])];best=g.validation_bce.min();assert int(g.loc[g.validation_bce.le(best+1e-12)].sort_values('updates').iloc[0].updates)==r['updates']
  for row in g.loc[g.updates.between(r['updates']-2,r['updates']+2)].itertuples():near.append(dict(kind=r['kind'],suffix=r['suffix'],chosen=r['updates'],updates=row.updates,bce=row.validation_bce,changes_vs_chosen=int(((val[row.arm]>0)!=(val[r['arm']]>0)).sum())))
 pd.DataFrame(near).to_csv(HERE/'selected_neighborhood.csv',index=False)
 w=pd.read_parquet(OUT/'weekly.parquet');metrics=pd.read_csv(OUT/'metrics.csv');assert len(w)==11800 and len(metrics)==40 and not w.duplicated(['arm','rule','fee','date']).any()
 np.testing.assert_allclose(w.net,w.long_net+w.short_net,atol=1e-12,rtol=0);np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1e-12,rtol=0)
 years=(pd.Timestamp('2026-10-19')-pd.Timestamp('2021-01-11')).days/365.2425
 for r in metrics.itertuples():
  g=w.loc[w.arm.eq(r.arm)&w.rule.eq(r.rule)&w.fee.eq(r.fee)].sort_values('date');assert len(g)==295;x=g.net.to_numpy();nav=np.r_[1.,np.cumprod(1+x)]
  values=[nav[-1]**(1/years)-1,np.max(1-nav/np.maximum.accumulate(nav)),x.mean()/x.std(ddof=1)*np.sqrt(52),np.sort(x)[:30].mean(),g.long_net.mean()*1e4,g.short_net.mean()*1e4]
  np.testing.assert_allclose(values,[r.annual_calendar,r.max_drawdown,r.sharpe,r.worst10_avg,r.long_bp,r.short_bp],atol=1e-12,rtol=0)
 summary=dict(status='passed',head_checks=600,validation_curves=200,chosen_groups=8,metrics=40,weekly_rows=11800,input_hashes=len(m['files']),source_hashes=len(m['source']),limitations='Only validation neighbors evaluated; original best3/2/6 neighborhood not fully covered; no unselected candidate test returns inspected.')
 (HERE/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(summary)
if __name__=='__main__':main()
