"""Five-seed completion of the existing 128-anchor candidate-pool full judge."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_anchor_linear_seeds as parent

ROOT=parent.ROOT
PRIOR=ROOT/'outputs/anchor_linear_seeds_v1'
OUT=ROOT/'outputs/anchor_judge_seeds_v1'
DEPENDENCY=ROOT/'outputs/pseries_linear_seeds_v1'
PROTOCOL=ROOT/'docs/research_20261120_anchor_judge_seeds_protocol.md'
SEEDS=parent.SEEDS
CONTROLS=('B0_direct','B0_linear','B0_raw_anchor_linear')
ARM='B0_anchor_full'
read,write,sha=parent.read,parent.write,parent.sha


def state(status,**values):
    note=dict(status=status,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**values)
    write(OUT/'state.json',note);print(note,flush=True)


def bind():
    # Change only this interpreter's output binding; representation caches remain the frozen parent.
    parent.OUT=OUT


def folder(seed):
    return (PRIOR if seed==42 else OUT)/f'seed{seed}'/'anchor_judge'


def identity():
    original=read(PRIOR/'input_manifest.json')
    parent.verify(original)
    assert read(PRIOR/'audit_20261120.json')['status']=='pass'
    complete=read(PRIOR/'report/complete.json')
    assert complete['status']=='complete'
    for name,digest in complete['evidence_sha256'].items():assert sha(Path(name))==digest,name
    assert sha(ROOT/'docs/research_20261119_anchor_linear_seeds_results.md')==complete['results_sha256']
    paths=[PROTOCOL,Path(__file__),ROOT/'scripts/report_anchor_judge_seeds.py',
        ROOT/'scripts/run_anchor_linear_seeds.py',ROOT/'scripts/prepare_anchor_linear_features.py',
        ROOT/'scripts/replay_pair_tournament.py',ROOT/'scripts/report_linear_seed_ensemble.py',
        ROOT/'scripts/report_rolling_anchor_seeds.py',ROOT/'scripts/render_experiment_tree.py',
        PRIOR/'input_manifest.json',PRIOR/'all_validation_locked.json',PRIOR/'representation_manifest.json',
        PRIOR/'report/complete.json',PRIOR/'report/weekly.parquet',PRIOR/'audit_20261120.json']
    files=dict(original['files'])
    files.update(read(PRIOR/'representation_manifest.json'))
    for seed in SEEDS:
        for phase in ('validation','test'):
            frame_path=parent.features.representation_path(seed,phase)
            assert frame_path.is_file() and frame_path.with_suffix('.json').is_file()
            meta=read(frame_path.with_suffix('.json'))
            assert meta['identity']==parent.features.expected_identity(seed,phase)
            assert sha(frame_path)==meta['sha256']
            files.update(meta['epoch_files'])
            paths += [frame_path,frame_path.with_suffix('.json')]
    paths += [folder(42)/name for name in ('heads.pt','validation_lock.json','input_manifest.json',
        'long_training_state.pt','short_training_state.pt','training.csv')]
    files.update({str(p):sha(p) for p in paths})
    return dict(files=files,seeds=list(SEEDS),controls=list(CONTROLS),candidate=ARM,
        discovery42=str(folder(42)),dependency=str(DEPENDENCY),
        budget=dict(epochs=12,training_weeks=408,updates_per_head=4896,new_heads=8,new_updates=39168,
                    reused_heads=2,total_five_seed_updates=48960))


def verify(manifest):parent.verify(manifest)


def load(seed):
    path=folder(seed);lock=read(path/'validation_lock.json')
    assert lock['seed']==seed and lock['kind']=='judge' and lock['dimension']==131 and lock['epochs']==12 and lock['rho']==.5
    assert lock['heads_sha256']==sha(path/'heads.pt')
    expected=sha((PRIOR if seed==42 else OUT)/'input_manifest.json')
    assert lock['input_hashes']['global_manifest']==expected
    assert lock['input_hashes']['oof_source_sha256']==sha(parent.old.OUT/f'seed{seed}/oof_source.parquet')
    assert lock['input_hashes']['validation_features_sha256']==sha(parent.features.representation_path(seed,'validation'))
    assert lock['input_hashes']['validation_meta_sha256']==sha(parent.features.representation_path(seed,'validation').with_suffix('.json'))
    states=torch.load(path/'heads.pt',map_location='cpu',weights_only=True);fitted={}
    assert set(states)=={'long','short'}
    for side,item in states.items():
        saved=torch.load(path/f'{side}_training_state.pt',map_location='cpu',weights_only=True)
        assert saved['input_hashes']==lock['input_hashes'] and saved['epoch']==12 and len(saved['history'])==12
        assert saved['history'][-1]['updates']==4896
        assert lock['selections'][side]['epoch']==saved['best_epoch']
        for key in ('center','scale'):torch.testing.assert_close(item[key],saved[key],rtol=0,atol=0)
        for name,value in item['state'].items():torch.testing.assert_close(value,saved['best_state'][name],rtol=0,atol=0)
        model=parent.model_for('judge',131);model.load_state_dict(item['state'])
        fitted[side]=(model.eval(),item['center'].numpy(),item['scale'].numpy())
    return fitted


def wait_dependency():
    while True:
        note=read(DEPENDENCY/'state.json')
        if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):
            raise RuntimeError(f'dependency did not complete: {note}')
        if note['status']=='complete':
            complete=read(DEPENDENCY/'report/complete.json');assert complete['status']=='complete'
            for name,digest in complete['evidence_sha256'].items():assert sha(Path(name))==digest,name
            assert sha(ROOT/'docs/research_20261120_pseries_linear_seeds_results.md')==complete['results_sha256']
            return
        state('waiting_dependency',dependency=note);time.sleep(30)


def replay(heads):
    archive=pd.read_parquet(PRIOR/'report/weekly.parquet')
    reference=archive.loc[archive.arm.isin(CONTROLS)].copy()
    weeks=[reference]
    for phase in ('validation','test'):
        loaded=[parent.features.source(seed,phase) for seed in SEEDS]
        schedule=loaded[0][1]
        for _,other in loaded:pd.testing.assert_frame_equal(schedule,other)
        for seed,(frame,_) in zip(SEEDS,loaded):
            for book,spec in parent.old.tail.BOOKS.items():
                counts=[]
                ordered=parent.ordered_frame(frame,'anchor_judge',heads[seed],book,'full',counts)
                target=OUT/'orders'/phase/f'seed{seed}';target.mkdir(parents=True,exist_ok=True)
                ordered[['date','symbol','score_long','score_short']].to_parquet(target/f'{book}_ranks.parquet',index=False)
                pd.DataFrame(counts).to_csv(target/f'{book}_counts.csv',index=False)
                for fee,borrow in parent.FEES:
                    week=parent.old.tail.run_book(ordered,schedule,spec,fee,borrow)[0]
                    case=dict(phase=phase,book=book,arm=ARM,seed=seed,ensemble=False,trade_bps=fee,borrow_annual=borrow)
                    if seed==42:
                        old=archive.loc[(archive.arm==ARM)&(archive.seed==42)&(archive.phase==phase)&(archive.book==book)&(archive.trade_bps==fee)]
                        np.testing.assert_array_equal(week.date,old.date)
                        for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                            np.testing.assert_allclose(week[column],old[column],rtol=0,atol=1e-12)
                    weeks.append(week.assign(**case))
        ordered=parent.ensemble([item[0] for item in loaded],[heads[s] for s in SEEDS],'anchor_judge',phase)
        for book,spec in parent.old.tail.BOOKS.items():
            for fee,borrow in parent.FEES:
                week=parent.old.tail.run_book(ordered[book],schedule,spec,fee,borrow)[0]
                weeks.append(week.assign(phase=phase,book=book,arm=ARM,seed=-1,ensemble=True,trade_bps=fee,borrow_annual=borrow))
    result=pd.concat(weeks,ignore_index=True)
    assert len(result)==64800 and not result.duplicated(['phase','book','arm','seed','trade_bps','date']).any()
    np.testing.assert_allclose(result.net,result.gross_ret-result.trading_cost-result.borrow_cost,rtol=0,atol=1e-12)
    report=OUT/'report';report.mkdir(exist_ok=True)
    result.to_parquet(report/'weekly.parquet',index=False)


def run(manifest):
    with parent.exclusive(OUT/'supervisor.lock'):
        wait_dependency();verify(manifest);heads={42:load(42)}
        for seed in SEEDS[1:]:
            verify(manifest);state('training_heads',seed=seed)
            parent.fit(seed,'anchor_judge');heads[seed]=load(seed)
        parent.immutable(OUT/'all_validation_locked.json',{str(s):sha(folder(s)/'validation_lock.json') for s in SEEDS})
        parent.immutable(OUT/'specs.json',[dict(seed=s,folder=str(folder(s)),reused=s==42,
            lock=str(folder(s)/'validation_lock.json'),epochs=12,updates_per_head=4896) for s in SEEDS])
        verify(manifest);state('replaying');replay(heads)
        verify(manifest);state('publishing')
        from report_anchor_judge_seeds import publish
        publish(OUT)
        verify(manifest);state('complete')


def self_check():
    parent.tournament.self_check()
    heads=load(42);assert set(heads)=={'long','short'}
    print('self-check passed: full judge antisymmetry/graph/candidates, exact committed discovery42 head and budget',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4);bind()
    with threadpool_limits(limits=4):
        if args.self_check:self_check()
        else:
            OUT.mkdir(parents=True,exist_ok=True)
            try:
                manifest=identity();parent.immutable(OUT/'input_manifest.json',manifest)
                parent.immutable(OUT/'rule_lock.json',dict(seeds=list(SEEDS),arm=ARM,controls=list(CONTROLS),
                    dimension=131,epochs=12,rho=.5,new_heads=8,dependency=str(DEPENDENCY),
                    candidate_pools=[100,50],fees=[[10,.0835],[30,.12]],
                    ensemble='equal complete common-pool integer Borda; final long exclusion before reranking short'))
                if args.run:run(manifest)
                else:print('prepared; no training started',flush=True)
            except Exception as error:
                if args.run:state('failed',error=repr(error))
                raise
