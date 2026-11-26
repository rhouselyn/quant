"""Train two B0 pair-loss variants and replay standard locked three-year selections."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from replay_tail_rerank import (ROOT, STANDARD, TAPE, BOOKS, snapshot, phase_proxy,
                               score_pair, run_book, yearly_stats, paired, sha256)
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility
from eval_weekly_architecture import fuse_epochs
from ensemble_best_window import window_for3

OUT = ROOT/'outputs/backbone_pair_v1'
BASE = ROOT/'outputs/dataset_v2/exploratory_F0/runs/research_B0_F0_s42_a1'
ARMS = {'PAIR_ADD': (.1, .5), 'PAIR_REPLACE': (.5, 0.)}


def command(script, *args):
    subprocess.run([sys.executable, '-u', str(ROOT/'scripts'/script), *map(str,args)],
                   check=True, cwd=ROOT)


def self_check():
    assert window_for3(1,8)==[1,2,3] and window_for3(8,8)==[6,7,8]
    assert window_for3(4,8)==[3,4,5]
    assert ARMS['PAIR_ADD']==(.1,.5) and ARMS['PAIR_REPLACE']==(.5,0.)
    print('self-check: fixed objectives and original centered windows passed',flush=True)


def main():
    self_check()
    OUT.mkdir(exist_ok=True)
    if (OUT/'report/complete.json').exists():
        raise FileExistsError(OUT/'report/complete.json')
    cfg = yaml.safe_load((BASE/'config.yaml').read_text(encoding='utf-8'))
    assert cfg['epochs']==8 and cfg['seed']==42 and cfg['rankic_weight']==.5
    development = Path(cfg['cache_path']).parent
    (OUT/'base_dev.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    paths = [Path(__file__),ROOT/'src/quant_mvp/hierarchy_engine.py', BASE/'config.yaml',
             development/'manifest.json',ROOT/'scripts/score_dataset_standard.py',
             ROOT/'scripts/evaluate_dataset_three_year.py',
             ROOT/'tests/test_backbone_random_pair.py']
    paths = sorted(set(paths + list((ROOT/'src/quant_mvp').glob('*.py'))))
    identity = {str(p):sha256(p) for p in paths}
    manifest = OUT/'input_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==identity
    else:
        manifest.write_text(json.dumps(identity,indent=2),encoding='utf-8')
    val, hist = [STANDARD/'snapshots'/p for p in ('validation','history')]
    specs = {}
    gpu_lock = ROOT/'outputs/dataset_v2/gpu.lock'
    with gpu_lock.open('x',encoding='utf-8') as lock:
        lock.write(json.dumps(dict(pid=os.getpid(),task='backbone_pair_v1')))
    try:
        for arm,(pair_weight,ic_weight) in ARMS.items():
            run = OUT/'runs'/f'research_{arm}_F0_s42_a1'
            config = dict(cfg,random_pair_weight=pair_weight,rankic_weight=ic_weight)
            config_path=OUT/f'{arm}.yaml'
            if config_path.exists():
                assert yaml.safe_load(config_path.read_text())==config
            else:
                config_path.write_text(yaml.safe_dump(config),encoding='utf-8')
            if not (run/'epoch_8.pt').exists():
                args=['train','--root',OUT,'--dev-data',development,'--cfg',config_path,
                      '--run',run,'--device','cuda']
                if (run/'training_state.pt').exists(): args.append('--resume')
                command('run_weekly_architecture.py',*args)
            assert yaml.safe_load((run/'config.yaml').read_text())==config
            scores=OUT/'scores'/arm
            scores.mkdir(parents=True,exist_ok=True)
            vpath=scores/'validation.parquet'
            if not vpath.exists():
                command('score_dataset_standard.py','validation','--run',run,'--snapshot',val,
                        '--out',vpath,'--device','cuda')
            selection=OUT/'selections'/arm
            lock_path=selection/'lock.json'
            if not lock_path.exists():
                command('evaluate_dataset_three_year.py','select','--run',run,'--scores',vpath,
                        '--snapshot',val,'--out',selection,'--tape',TAPE)
            specs[arm]=(run,vpath,lock_path,scores/'test.parquet')
        # All candidate selections exist before any new candidate history score is produced.
        for arm,(run,vpath,lock_path,tpath) in specs.items():
            if not tpath.exists():
                command('score_dataset_standard.py','test','--run',run,'--snapshot',hist,
                        '--lock',lock_path,'--out',tpath,'--device','cuda')
    finally:
        gpu_lock.unlink()

    proxies = [phase_proxy(d,snapshot(d),TAPE,TAPE.with_name('eligibility.parquet'),phase=p)
               for d,p in ((val,'validation'),(hist,'test'))]
    sources={}
    for arm,(_,vpath,lock_path,tpath) in specs.items():
        lock=json.loads(lock_path.read_text(encoding='utf-8'))
        assert lock['validation_weeks']==153
        for phase,path,proxy in zip(('validation','test'),(vpath,tpath),proxies):
            frame,schedule,_=proxy
            scores=pd.read_parquet(path)
            scores['date']=pd.to_datetime(scores['date'])
            sources[arm,phase]=score_pair(frame,fuse_epochs(scores,lock['long_epochs']),
                                          fuse_epochs(scores,lock['short_epochs']),schedule)
    archive=pd.read_parquet(ROOT/'outputs/tail_rerank_v1/report/weekly.parquet')
    stats,years,weeks,pairs=[],[],[],[]
    for phase,(_,schedule,_) in zip(('validation','test'),proxies):
        assert len(schedule)==(153 if phase=='validation' else 297)
        for book,spec in BOOKS.items():
            for fee,borrow in ((10,.0835),(30,.12)):
                base=archive.query('phase==@phase and book==@book and arm=="b0" and trade_bps==@fee').copy()
                np.testing.assert_array_equal(base.date,schedule.date)
                books={'B0':base}
                for arm in ARMS:
                    books[arm]=run_book(sources[arm,phase],schedule,spec,fee,borrow)[0]
                for arm,ledger in books.items():
                    case=dict(phase=phase,book=book,arm=arm,trade_bps=fee,borrow_annual=borrow)
                    np.testing.assert_allclose(ledger.net,ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost,atol=1e-12)
                    stats.append(dict(**case,**yearly_stats(ledger)))
                    weeks.append(ledger.assign(**case))
                    for year,g in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case,year=int(year),partial_year=year==2026,**yearly_stats(g)))
                for arm in ARMS:
                    pairs.append(dict(phase=phase,book=book,arm=arm,control='B0',trade_bps=fee,
                                      **paired(books[arm].net.to_numpy(),base.net.to_numpy())))
        print(phase,'replay complete',flush=True)
    report=OUT/'report';report.mkdir(exist_ok=True)
    for name,rows in [('metrics',stats),('yearly',years),('paired',pairs)]:
        pd.DataFrame(rows).to_csv(report/(name+'.csv'),index=False)
    weekly=pd.concat(weeks,ignore_index=True)
    assert len(weekly)==8100 and not weekly.duplicated(['phase','book','arm','trade_bps','date']).any()
    weekly.to_parquet(report/'weekly.parquet',index=False)
    (report/'complete.json').write_text(json.dumps(dict(status='complete',rows=len(weekly),
        selections={arm:sha256(v[2]) for arm,v in specs.items()},source_sha256=sha256(Path(__file__))),indent=2),encoding='utf-8')
    print('complete',len(weekly),'weekly records',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:self_check()
        else:main()
