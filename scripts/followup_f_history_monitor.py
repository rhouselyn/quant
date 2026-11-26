"""Conditionally freeze F and matched B0 history after two-seed validation."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import fuse_epochs,fuse_seeds
R=ROOT/'outputs/weekly_followup_v1'


def wait_job(name):
 p=R/'queue/state'/f'{name}.json'
 while not p.exists() or json.loads(p.read_text()).get('state') not in ('done','failed','BLOCKED'):time.sleep(15)
 if json.loads(p.read_text())['state']!='done':raise RuntimeError(f'{name} failed')


def main():
 p=R/'eval/F_2seed_fixed2_vs_B0_v2/metrics.json'
 while not p.exists() or not (p.parent/'weekly.parquet').is_file():
  state=R/'queue/state/F_s43_fixed2_a1.json'
  if state.exists() and json.loads(state.read_text()).get('state') in ('failed','BLOCKED'):raise RuntimeError('F seed43 failed')
  time.sleep(15)
 m=json.loads(p.read_text());a=m['long/L40/full/10'];b=m['long/L40/full/30'];delta=a['candidate']['sharpe']-a['control']['sharpe']
 eligible=(a['paired']['mean_bps']>0 or delta>0) and b['paired']['mean_bps']>=-2
 decision=dict(eligible=eligible,mean_bps=a['paired']['mean_bps'],sharpe_delta=delta,stress_bps=b['paired']['mean_bps'],mdd_delta=a['candidate']['max_drawdown']-a['control']['max_drawdown'],note='post-hoc two-seed candidate; historical window was previously read')
 (R/'registry/F_2seed_history_decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 if not eligible:print('F history not triggered',flush=True);return
 runs={'F42':ROOT/'outputs/weekly_architecture_v1/runs/F_s42','F43':R/'runs/F_s43_fixed2_a1','B042':ROOT/'outputs/weekly_architecture_v1/runs/B0_s42','B043':ROOT/'outputs/weekly_architecture_v1/runs/B0_s43'}
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();entries=[]
 for name,run in runs.items():entries.append(dict(run=str(run),epochs=[3,4,5],config_sha256=sha(run/'config.yaml'),checkpoint_sha256={str(e):sha(run/f'epoch_{e}.pt') for e in (3,4,5)}))
 lock=R/'registry/F_2seed_history_lock.json';lock.write_text(json.dumps(dict(runs=entries,decision=decision),indent=2),encoding='utf-8')
 for name,run in runs.items():
  ident=f'F2_{name}_history_v1';out=R/'eval'/ident;job=dict(id=ident,priority=49,needs=['registry/F_2seed_history_lock.json'],commands=[['python','-u','scripts/run_weekly_architecture.py','history-scores','--device','cuda','--cfg',str(run/'config.yaml'),'--run',str(run),'--lock',str(lock),'--out',str(out)]],outputs=[f'eval/{ident}/history_scores.parquet']);path=R/'queue/inbox'/f'{ident}.json'
  if path.exists():raise FileExistsError(path)
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(job,indent=2));os.replace(tmp,path)
 print('F and matched B0 historical jobs queued',flush=True)
 for name in runs:wait_job(f'F2_{name}_history_v1')
 cache=R/'cache/F_2seed_history';cache.mkdir(parents=True,exist_ok=True)
 for arm in ('F','B0'):
  frames=[]
  for seed in (42,43):
   frame=pd.read_parquet(R/f'eval/F2_{arm}{seed}_history_v1/history_scores.parquet');frame['date']=pd.to_datetime(frame.date);frames.append(fuse_epochs(frame,[3,4,5]))
  combined=fuse_seeds(frames);out=cache/arm;out.mkdir(exist_ok=True);pd.concat([combined.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(out/'history_scores.parquet',index=False)
 cmd=[sys.executable,'-u','scripts/followup_compare.py','--phase','history','--candidate',str(cache/'F'),'--control',str(cache/'B0'),'--b0',str(cache/'B0'),'--data','data/sw_580_observed_features_2000_fri_path30','--sessions',str(R/'cache/open_sessions.parquet'),'--out',str(R/'eval/F_2seed_fixed2_history_vs_B0_v1'),'--long-only']
 subprocess.run(cmd,cwd=ROOT,check=True);print('F matched history compared',flush=True)


if __name__=='__main__':main()
