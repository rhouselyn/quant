"""Evaluate the second frozen day-block seed and conditionally queue DYN8."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import load_scores
R=ROOT/'outputs/weekly_followup_v1';DATA=ROOT/'outputs/weekly_architecture_v1/dev_data'


def compare(candidate,control,out,b0=None):
 if (out/'metrics.json').is_file() and (out/'weekly.parquet').is_file():return
 cmd=[sys.executable,'-u','scripts/followup_compare.py','--candidate',str(candidate),'--control',str(control),'--data',str(DATA),'--sessions',str(R/'cache/open_sessions.parquet'),'--out',str(out),'--long-only']
 if b0:cmd.extend(['--b0',str(b0)])
 subprocess.run(cmd,cwd=ROOT,check=True)


def main():
 job='DAY8_frozen_s43_a1';state=R/'queue/state'/f'{job}.json'
 while not state.exists() or json.loads(state.read_text()).get('state') not in ('done','failed','BLOCKED'):time.sleep(15)
 if json.loads(state.read_text())['state']!='done':raise RuntimeError('DAY8 seed43 failed')
 run=R/'runs'/job;ref=pd.read_parquet(ROOT/'outputs/weekly_architecture_v1/runs/B0_s43/dev_scores.parquet');ref=ref[ref.epoch.eq(3)]
 base=pd.read_parquet(run/'BASE/dev_scores.parquet');base=base[base.epoch.eq(3)].copy();ref=ref.copy()
 base['date']=pd.to_datetime(base.date);ref['date']=pd.to_datetime(ref.date)
 check=base.merge(ref,on=['date','symbol','epoch'],suffixes=('_actual','_ref'),validate='one_to_one')
 if len(check)!=len(base) or len(check)!=len(ref):raise ValueError('DAY8 baseline coverage differs')
 np.testing.assert_allclose(check.score_actual,check.score_ref,rtol=1e-4,atol=2e-5,equal_nan=True)
 for a,b in [('DAY8','BASE'),('WRES8','BASE'),('DAY8','WRES8')]:compare(run/a,run/b,R/f'eval/{a}_s43_vs_{b}_v1')
 cache=R/'cache/day8_2seed';cache.mkdir(parents=True,exist_ok=True)
 for arm in ('DAY8','WRES8','BASE'):
  paths=[R/f'runs/DAY8_frozen_s{seed}_a1'/arm for seed in (42,43)];frame=load_scores(paths,[[2,3,4],[2,3,4]],DATA);out=cache/arm;out.mkdir(exist_ok=True)
  pd.concat([frame.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(out/'dev_scores.parquet',index=False)
 for parent in ('BASE','WRES8'):compare(cache/'DAY8',cache/parent,R/f'eval/DAY8_2seed_vs_{parent}_v1',cache/'BASE')
 decisions={}
 for name,path in [('seed43_base',R/'eval/DAY8_s43_vs_BASE_v1'),('seed43_wres',R/'eval/DAY8_s43_vs_WRES8_v1'),('ensemble_base',R/'eval/DAY8_2seed_vs_BASE_v1'),('ensemble_wres',R/'eval/DAY8_2seed_vs_WRES8_v1')]:
  m=json.loads((path/'metrics.json').read_text());a=m['long/L20/full/10'];stress=m['long/L20/full/30']
  decisions[name]=dict(mean_bps=a['paired']['mean_bps'],sharpe_delta=a['candidate']['sharpe']-a['control']['sharpe'],stress_bps=stress['paired']['mean_bps'],mdd_delta=a['candidate']['max_drawdown']-a['control']['max_drawdown'])
 eligible=all((v['mean_bps']>0 or v['sharpe_delta']>0) and v['stress_bps']>=-2 for v in decisions.values())
 decision={'eligible':eligible,'checks':decisions,'note':'post-hoc fixed-surprise dynamic control after two-seed daily validation'}
 decision_path=R/'registry/DYN8_seed42_decision.json';tmp=decision_path.with_suffix('.tmp')
 tmp.write_text(json.dumps(decision,indent=2),encoding='utf-8');os.replace(tmp,decision_path)
 if not eligible:print('dynamic control not triggered',flush=True);return
 ident='DYN8_frozen_s42_a1';script=ROOT/'scripts/followup_dynamic_day8.py';data=R/'cache/dynamic_day8_v1.npz'
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 job=dict(id=ident,priority=47,needs=['registry/DYN8_seed42_decision.json'],cfg_sha256=sha(script),data_sha256=sha(data),commands=[['python','-u',str(script),'--run','outputs/weekly_architecture_v1/runs/B0_s42','--dynamic',str(data),'--out',str(R/'runs'/ident),'--seed','42']],outputs=[f'runs/{ident}/DYN8/dev_scores.parquet'])
 path=R/'queue/inbox'/f'{ident}.json'
 if path.exists():raise FileExistsError(path)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(job,indent=2));os.replace(tmp,path);print('dynamic seed42 queued',flush=True)


if __name__=='__main__':main()
