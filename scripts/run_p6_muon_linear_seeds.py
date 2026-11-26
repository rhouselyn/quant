"""Original 33-input reranker on five P6 Muon/SquaredReLU backbones."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

import run_pseries_linear_seeds as p

ROOT,SRC,q=p.ROOT,p.SRC,p.q
OUT=ROOT/'outputs/p6_muon_linear_seeds_v1'
PARENT=ROOT/'outputs/p6_muon_seeds_v1'
DEPENDENCY=ROOT/'outputs/bce_week_components_v1'
FAMILY='P6_MUON_SQRELU'
SEEDS=p.SEEDS
PROTOCOL=ROOT/'docs/research_20261120_p6_muon_linear_seeds_protocol.md'


def bind():
    p.OUT,q.OUT=OUT,OUT
    p.FAMILIES=(FAMILY,)
    q.ARMS=('P6',FAMILY)


def completed(batch,marker,field):
    note=q.read(batch/'state.json')
    if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):
        raise RuntimeError(f'dependency failed: {batch}: {note}')
    if note['status']!='complete':return False
    result=q.read(batch/marker);assert result['status']=='complete'
    for name,digest in result[field].items():
        path=Path(name) if Path(name).is_absolute() else batch/name
        assert q.sha(path)==digest,path
    return True


def parents():
    records=q.read(PARENT/'specs.json')
    selected={(s['arm'],s['seed']):s for s in records if s['arm']==FAMILY}
    assert set(selected)=={(FAMILY,seed) for seed in SEEDS}
    return selected


def prepare():
    bind();OUT.mkdir(parents=True,exist_ok=True)
    assert PROTOCOL.is_file(),f'write protocol before freezing: {PROTOCOL}'
    assert completed(PARENT,'report/complete.json','evidence'),'P6 parent is not complete'
    selected=parents()
    frozen=q.read(q.OLD/'frozen_manifest.json')['frozen_files']
    paths=[PROTOCOL,Path(__file__),ROOT/'scripts/report_p6_muon_linear_seeds.py',
        ROOT/'scripts/run_pseries_linear_seeds.py',ROOT/'scripts/report_pseries_linear_seeds.py',
        ROOT/'scripts/report_anchor_judge_seeds.py',ROOT/'scripts/render_experiment_tree.py',
        ROOT/'scripts/report_linear_seed_ensemble.py',ROOT/'scripts/report_rolling_anchor_seeds.py',
        PARENT/'report/complete.json',PARENT/'specs.json',PARENT/'input_manifest.json',
        PARENT/'rule_lock.json',PARENT/'report/weekly.parquet',q.OLD/'frozen_manifest.json',
        ROOT/'outputs/linear_seed_ensemble_v1/report/weekly.parquet',p.linear.SOURCE,p.linear.TRAIN_WEEKLY,
        q.TAPE,q.TAPE.with_name('eligibility.parquet')]
    for name,digest in frozen.items():
        assert q.sha(SRC/name)==digest,name
        paths.append(SRC/name)
    # Record the actual transitive local helpers imported by the unchanged parent runner.
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and (path:=Path(file)).suffix=='.py' and path.resolve().parent==ROOT/'scripts':paths.append(path.resolve())
    for directory in (q.TRAIN,q.STANDARD/'validation',q.STANDARD/'history'):
        manifest=q.read(directory/'manifest.json');paths.append(directory/'manifest.json')
        for name,digest in manifest['files'].items():
            assert q.sha(directory/name)==digest,name
            paths.append(directory/name)
    for spec in selected.values():
        q.verify_scores(spec,'validation');q.verify_scores(spec,'test')
        run=Path(spec['run']);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
        assert cfg['seed']==spec['seed'] and cfg['epochs']==8 and cfg['within_group_pair_weight']==.1
        assert cfg['optimizer']=='muon' and cfg['temporal_ffn_activation']=='squared_relu'
        assert cfg['fit_cutoff']=='2018-01-01T00:00:00+08:00'
        saved=torch.load(run/'training_state.pt',map_location='cpu',weights_only=True)
        assert saved['completed_epochs']==8 and json.loads(saved['config_json'])==cfg
        assert saved['identity']['source']=={f.name:q.sha(f) for f in sorted((SRC/'src/quant_mvp').glob('*.py'))}
        paths += [Path(spec[k]) for k in ('validation_scores','test_scores','lock')]
        paths += [Path(spec[k]).with_suffix('.json') for k in ('validation_scores','test_scores')]
        paths += [run/name for name in ('config.yaml','preprocessing.json','training_state.pt','train_verification.json','training_protocol.json')]
        paths += [run/f'epoch_{e}.pt' for e in range(1,9)]
    manifest=dict(files={str(path):q.sha(path) for path in sorted(set(paths))},families=[FAMILY],seeds=list(SEEDS),
        budget=dict(prefix_fits=10,prefix_epochs=8,heads=10,head_epochs=12,updates_per_head=4896),
        dependency=str(DEPENDENCY),parent=str(PARENT),source=str(SRC))
    q.immutable(OUT/'input_manifest.json',manifest)
    q.immutable(OUT/'rule_lock.json',dict(families=[FAMILY],seeds=list(SEEDS),features=p.linear.FEATURES,
        dimension=33,epochs=12,rho=.25,fees=[[10,.0835],[30,.12]],
        fusion='raw financial epoch means then one full-pool zscore per leg/date',
        ensemble='complete common ranks; integer Borda; common final long exclusion',dependency=str(DEPENDENCY)))
    return manifest


def wait_dependencies():
    while not completed(PARENT,'report/complete.json','evidence'):
        q.state('waiting_dependencies',parent_complete=False,parent=str(PARENT))
        time.sleep(30)
    while True:
        tail_ok=completed(DEPENDENCY,'complete.json','artifacts')
        if tail_ok:return
        q.state('waiting_dependencies',parent_complete=True,tail_complete=False,tail=str(DEPENDENCY))
        time.sleep(30)


def replay(selected,heads):
    weekly=[];saved=p.linear.OUT;p.linear.OUT=OUT
    try:
        for phase in ('validation','test'):
            loaded=[p.source(selected[FAMILY,seed],phase) for seed in SEEDS];schedule=loaded[0][1]
            for seed,(frame,other,raw) in zip(SEEDS,loaded):
                pd.testing.assert_frame_equal(schedule,other)
                for book,budget in p.linear.tail.BOOKS.items():
                    refined=p.linear.tail.reranked(frame,p.linear.FEATURES,heads[FAMILY,seed],book)
                    for fee,borrow in ((10,.0835),(30,.12)):
                        reference=p.linear.tail.run_book(raw,schedule,budget,fee,borrow)[0]
                        for kind,data in (('direct',frame),('linear',refined)):
                            ledger=p.linear.tail.run_book(data,schedule,budget,fee,borrow)[0]
                            if kind=='direct':
                                for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
                                    np.testing.assert_allclose(ledger[column],reference[column],rtol=0,atol=1e-12)
                            weekly.append(ledger.assign(phase=phase,book=book,arm=FAMILY+'_'+kind,seed=seed,
                                ensemble=False,trade_bps=fee,borrow_annual=borrow))
            for kind in ('direct','linear'):
                fitted=[heads[FAMILY,seed] if kind=='linear' else {} for seed in SEEDS]
                ordered=p.linear.ensemble_orders([item[0] for item in loaded],fitted,phase,FAMILY+'_'+kind)
                for book,budget in p.linear.tail.BOOKS.items():
                    for fee,borrow in ((10,.0835),(30,.12)):
                        ledger=p.linear.tail.run_book(ordered[book],schedule,budget,fee,borrow)[0]
                        weekly.append(ledger.assign(phase=phase,book=book,arm=FAMILY+'_'+kind,seed=-1,
                            ensemble=True,trade_bps=fee,borrow_annual=borrow))
    finally:p.linear.OUT=saved
    report=OUT/'report';report.mkdir(exist_ok=True)
    frame=pd.concat(weekly,ignore_index=True);assert len(frame)==32400
    frame.to_parquet(report/'weekly.parquet',index=False)
    parent=pd.read_parquet(PARENT/'report/weekly.parquet')
    reference=parent.loc[parent.arm.eq(FAMILY)].copy();reference.arm=reference.arm+'_direct'
    assert len(reference)==16200
    reference.to_parquet(report/'direct_reference.parquet',index=False)


def verify_oof():
    for seed in SEEDS:
        folder=OUT/FAMILY/f'seed{seed}'
        for year in (2010,2014):
            run=folder/f'encoder{year}/runs/research_{FAMILY}_F0_s{seed}_a1'
            saved=torch.load(run/'training_state.pt',map_location='cpu',weights_only=True)
            cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
            assert saved['completed_epochs']==8 and json.loads(saved['config_json'])==cfg
            assert pd.Timestamp(cfg['fit_cutoff']).year==year and cfg['seed']==seed
            assert saved['identity']['source']=={f.name:q.sha(f) for f in sorted((SRC/'src/quant_mvp').glob('*.py'))}


def run(manifest):
    bind()
    with q.exclusive(OUT/'supervisor.lock'):
        wait_dependencies();q.verify(manifest);selected=parents();files={}
        for spec in selected.values():
            for key in ('validation_scores','test_scores','lock'):files[spec[key]]=q.sha(spec[key])
            for name in ('config.yaml','preprocessing.json','training_state.pt'):
                path=Path(spec['run'])/name;files[str(path)]=q.sha(path)
        q.immutable(OUT/'parents_manifest.json',dict(files=files,specs=list(selected.values())))
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            for seed in SEEDS:
                q.verify(manifest);p.prepare_oof(FAMILY,seed,selected[FAMILY,seed])
        verify_oof()
        q.immutable(OUT/'oof_manifest.json',{str(path):q.sha(path) for path in OUT.glob('*/seed*/oof*') if path.is_file()})
        heads={}
        for seed in SEEDS:
            q.verify(manifest);q.verify(q.read(OUT/'parents_manifest.json'));q.verify(dict(files=q.read(OUT/'oof_manifest.json')))
            q.state('training_linear_heads',family=FAMILY,seed=seed)
            heads[FAMILY,seed]=p.fit(FAMILY,seed,selected[FAMILY,seed])
        q.immutable(OUT/'all_validation_locked.json',{f'{FAMILY}/{seed}':q.sha(OUT/FAMILY/f'seed{seed}/validation_lock.json') for seed in SEEDS})
        q.immutable(OUT/'specs.json',list(selected.values()))
        q.verify(manifest);q.verify(q.read(OUT/'parents_manifest.json'));q.verify(dict(files=q.read(OUT/'oof_manifest.json')))
        q.state('replaying');replay(selected,heads)
        from report_p6_muon_linear_seeds import publish
        q.verify(manifest);q.verify(q.read(OUT/'parents_manifest.json'));q.verify(dict(files=q.read(OUT/'oof_manifest.json')))
        publish(OUT);q.state('complete')


def self_check():
    bind();p.self_check()
    global PARENT,DEPENDENCY
    saved_parent,saved_dependency=PARENT,DEPENDENCY
    try:
        with tempfile.TemporaryDirectory() as directory:
            PARENT=Path(directory)/'parent';DEPENDENCY=Path(directory)/'tail'
            for folder,marker,key in ((PARENT,'report/complete.json','evidence'),(DEPENDENCY,'complete.json','artifacts')):
                q.write(folder/'state.json',dict(status='complete'));q.write(folder/'asset.json',{})
                q.write(folder/marker,dict(status='complete',**{key:{str(folder/'asset.json'):q.sha(folder/'asset.json')}}))
            wait_dependencies()
            q.write(DEPENDENCY/'asset.json',dict(changed=True))
            try:wait_dependencies()
            except AssertionError:pass
            else:raise AssertionError('changed tail artifact accepted')
            q.write(DEPENDENCY/'state.json',dict(status='failed'))
            try:wait_dependencies()
            except RuntimeError:pass
            else:raise AssertionError('failed tail accepted')
            with q.exclusive(Path(directory)/'lock'):
                try:
                    with q.exclusive(Path(directory)/'lock'):pass
                except RuntimeError:pass
                else:raise AssertionError('duplicate supervisor accepted')
    finally:PARENT,DEPENDENCY=saved_parent,saved_dependency
    print('self-check passed: unchanged linear/normalization semantics, dependency hashes/failure and exclusive lock',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        try:
            if args.self_check:self_check()
            else:
                manifest=prepare()
                if args.run:run(manifest)
                else:print('prepared; ten eight-epoch prefixes and ten linear heads, no training started',flush=True)
        except Exception as error:
            if args.run:q.state('failed',error=repr(error))
            raise
