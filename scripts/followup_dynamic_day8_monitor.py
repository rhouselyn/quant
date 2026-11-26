"""Evaluate fixed-surprise dynamic chunks and conditionally replicate a seed."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from eval_weekly_architecture import load_scores
R=ROOT/'outputs/weekly_followup_v1';DATA=ROOT/'outputs/weekly_architecture_v1/dev_data'


def wait_job(job):
 p=R/'queue/state'/f'{job}.json'
 while not p.exists() or json.loads(p.read_text()).get('state') not in ('done','failed','BLOCKED'):time.sleep(15)
 if json.loads(p.read_text())['state']!='done':raise RuntimeError(f'{job} failed')


def compare(candidate,control,out,b0=None):
 if (out/'metrics.json').is_file() and (out/'weekly.parquet').is_file():return
 cmd=[sys.executable,'-u','scripts/followup_compare.py','--candidate',str(candidate),'--control',str(control),'--data',str(DATA),'--sessions',str(R/'cache/open_sessions.parquet'),'--out',str(out),'--long-only']
 if b0:cmd.extend(['--b0',str(b0)])
 subprocess.run(cmd,cwd=ROOT,check=True)


def main():
 decision=R/'registry/DYN8_seed42_decision.json'
 while not decision.exists():time.sleep(15)
 if not json.loads(decision.read_text())['eligible']:print('dynamic control not triggered',flush=True);return
 wait_job('DYN8_frozen_s42_a1');dynamic=R/'runs/DYN8_frozen_s42_a1/DYN8';fixed=R/'runs/DAY8_frozen_s42_a1'
 for parent in ('DAY8','WRES8','BASE'):compare(dynamic,fixed/parent,R/f'eval/DYN8_s42_vs_{parent}_v1')
 checks={}
 for parent in ('DAY8','WRES8'):
  m=json.loads((R/f'eval/DYN8_s42_vs_{parent}_v1/metrics.json').read_text());a=m['long/L20/full/10'];b=m['long/L20/full/30'];checks[parent]=dict(mean_bps=a['paired']['mean_bps'],sharpe_delta=a['candidate']['sharpe']-a['control']['sharpe'],stress_bps=b['paired']['mean_bps'])
 eligible=all((v['mean_bps']>0 or v['sharpe_delta']>0) and v['stress_bps']>=-2 for v in checks.values())
 (R/'registry/DYN8_seed43_decision.json').write_text(json.dumps(dict(eligible=eligible,checks=checks),indent=2),encoding='utf-8')
 if not eligible:print('dynamic seed43 not triggered',flush=True);return
 name='DYN8_frozen_s43_a1';script=ROOT/'scripts/followup_dynamic_day8.py';cache=R/'cache/dynamic_day8_v1.npz';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 job=dict(id=name,priority=48,needs=['registry/DYN8_seed43_decision.json'],cfg_sha256=sha(script),data_sha256=sha(cache),commands=[['python','-u',str(script),'--run','outputs/weekly_architecture_v1/runs/B0_s43','--dynamic',str(cache),'--out',str(R/'runs'/name),'--seed','43']],outputs=[f'runs/{name}/DYN8/dev_scores.parquet'])
 path=R/'queue/inbox'/f'{name}.json'
 if path.exists():raise FileExistsError(path)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(job,indent=2));os.replace(tmp,path);print('dynamic seed43 queued',flush=True)
 wait_job(name);dynamic=R/'runs'/name/'DYN8';fixed=R/'runs/DAY8_frozen_s43_a1'
 for parent in ('DAY8','WRES8','BASE'):compare(dynamic,fixed/parent,R/f'eval/DYN8_s43_vs_{parent}_v1')
 cache=R/'cache/DYN8_2seed';cache.mkdir(parents=True,exist_ok=True)
 for arm in ('DYN8','DAY8','WRES8','BASE'):
  paths=[R/f'runs/{"DYN8" if arm=="DYN8" else "DAY8"}_frozen_s{seed}_a1'/arm for seed in (42,43)];frame=load_scores(paths,[[2,3,4],[2,3,4]],DATA);folder=cache/arm;folder.mkdir(exist_ok=True);pd.concat([frame.assign(epoch=e) for e in (2,3,4)],ignore_index=True).to_parquet(folder/'dev_scores.parquet',index=False)
 for parent in ('DAY8','WRES8','BASE'):compare(cache/'DYN8',cache/parent,R/f'eval/DYN8_2seed_vs_{parent}_v1',cache/'BASE')
 print('dynamic comparisons completed',flush=True)


if __name__=='__main__':main()
