"""Queued P6 versus P6 Muon/SquaredReLU replicas with the original P6 objective."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

import run_p4_muon_seeds as q

ROOT, OLD, SRC = q.ROOT, q.OLD, q.SRC
OUT = ROOT/'outputs/p6_muon_seeds_v1'
ARMS = ('P6', 'P6_MUON_SQRELU')
SEEDS = q.SEEDS
PROTOCOL = ROOT/'docs/research_20261120_p6_muon_seeds_protocol.md'
CATALOG = ROOT/'outputs/group_fox_v1/catalog.json'
LEGACY_SOURCE = ROOT/'outputs/group_fox_v1/source/19947f8ea318750a'
DEPENDENCIES = (ROOT/'outputs/anchor_linear_seeds_v1', ROOT/'outputs/bce_backbone_factor_v1')


def bind():
    q.OUT, q.ARMS = OUT, ARMS


def original():
    row = next(r for r in q.read(CATALOG)['members'] if r['arm']=='P6')
    assert (row['seed'],row['budget']) == (42,8)
    return dict(arm='P6',seed=42,**{k:row[k] for k in ('run','validation_scores','test_scores','lock')})


def cpu_parity():
    """Check active P6 paths in separate interpreters so module caches cannot hide source drift."""
    OUT.mkdir(parents=True,exist_ok=True)
    code = r'''
import json,sys,torch,yaml,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
torch.set_num_threads(1);torch.manual_seed(42)
run=Path(sys.argv[2]);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
cfg.update(n_features=4,d_model=8,embedding_dim=8,n_layers=1,temporal_heads=2,lookback=4,
           encoder_chunk_size=16,dropout=0.,activation_checkpointing=False)
pre=json.loads((run/'preprocessing.json').read_text(encoding='utf8'))
model=build_model(cfg,np.arange(12)//6,pre)
with torch.no_grad():model.alpha_head.weight.normal_()
initial={n:p.detach().clone() for n,p in model.state_dict().items()}
x=torch.randn(2,12,4,4);market=torch.randn(2,6);available=torch.ones(2,12,dtype=torch.bool)
available[0,-1]=False;y=torch.randn(2,12)*.03;y[~available]=float('nan')
output=model(x,None,market,available)
torch.manual_seed(17)
loss=date_mean_nll(output,y,available,cfg['distribution_family'],mean_s_ref=model.s_ref)
pair=within_group_pair_loss(output,y,available,model.s_ref)
assert pair is not None and torch.isfinite(pair)
loss=loss+cfg['within_group_pair_weight']*pair
optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
loss.backward()
grads={n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()}
assert any(v is not None and v.abs().sum()>0 for n,v in grads.items() if n.startswith('encoder.'))
optimizer.step()
torch.save(dict(initial=initial,output={k:v for k,v in output.items() if isinstance(v,torch.Tensor)},
                loss=loss.detach(),pair=pair.detach(),gradients=grads,updated=model.state_dict()),sys.argv[3])
'''
    run = Path(original()['run'])
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for label,source in (('original',LEGACY_SOURCE),('frozen',SRC)):
            path = Path(folder)/(label+'.pt')
            subprocess.run([sys.executable,'-c',code,str(source/'src'),str(run),str(path)],cwd=ROOT,check=True)
            paths.append(path)
        a,b = [torch.load(p,map_location='cpu',weights_only=True) for p in paths]
        for field in a:
            if isinstance(a[field],dict):
                assert a[field].keys()==b[field].keys(),field
                for name,value in a[field].items():
                    other=b[field][name]
                    if value is None:
                        assert other is None,(field,name)
                    else:
                        torch.testing.assert_close(value,other,rtol=0,atol=0,equal_nan=True,msg=f'{field}/{name}')
            else:
                torch.testing.assert_close(a[field],b[field],rtol=0,atol=0,equal_nan=True,msg=field)
    note=dict(status='pass',runner_sha256=q.sha(Path(__file__)),original_source=str(LEGACY_SOURCE),
        frozen_source=str(SRC),checks=['P6 default parameters','probability outputs','faithful NLL and within-group pair',
        'all parameter gradients','one AdamW update'],device='cpu',scope='synthetic small P6; unchanged .1 within-group pair')
    q.write(OUT/'cpu_parity.json',note)
    return note


def prepare():
    bind()
    assert PROTOCOL.is_file(),f'Write protocol before freezing: {PROTOCOL}'
    frozen=q.read(OLD/'frozen_manifest.json')['frozen_files']
    for name,digest in frozen.items():
        assert q.sha(SRC/name)==digest,name
    for name in ('cpu_selfcheck.json','cuda_selfcheck.json'):
        assert q.read(OLD/name)['status']=='passed'
    cpu_parity()
    spec=original();run=Path(spec['run'])
    cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
    assert (cfg['epochs'],cfg['seed'],cfg['batch_size'],cfg['learning_rate'],cfg['weight_decay'])==(8,42,16,.0008,1e-5)
    assert cfg['fit_cutoff']=='2018-01-01T00:00:00+08:00'
    assert cfg['within_group_pair_weight']==.1 and cfg['loss']=='faithful_mean_nll' and cfg['distribution_family']=='normal_log'
    assert not any(cfg.get(k) for k in ('random_pair_weight','portfolio_auxiliary','decision_residual_head','market_history'))
    saved=torch.load(run/'training_state.pt',map_location='cpu',weights_only=True)
    assert saved['completed_epochs']==8 and json.loads(saved['config_json'])==cfg
    source=saved['identity']['source']
    assert source=={p.name:q.sha(p) for p in sorted((LEGACY_SOURCE/'src/quant_mvp').glob('*.py'))}
    q.verify_scores(spec,'validation');q.verify_scores(spec,'test')
    paths=[PROTOCOL,Path(__file__),ROOT/'scripts/report_p6_muon_seeds.py',ROOT/'scripts/run_p4_muon_seeds.py',
        ROOT/'scripts/report_p4_muon_seeds.py',OLD/'frozen_manifest.json',OLD/'cpu_selfcheck.json',
        OLD/'cuda_selfcheck.json',OUT/'cpu_parity.json',CATALOG,q.TAPE,q.TAPE.with_name('eligibility.parquet'),
        ROOT/'outputs/group_fox_v1/report/metrics.csv',ROOT/'outputs/group_fox_v1/report/weekly.parquet']
    paths += [SRC/name for name in frozen]+list((LEGACY_SOURCE/'src/quant_mvp').glob('*.py'))
    paths += [ROOT/'scripts'/name for name in ('report_rolling_anchor_seeds.py','replay_tail_rerank.py',
        'replay_longshort_prediction.py','replay_industry_mlp.py','replay_industry_allocation.py','replay_kit_risk.py',
        'evaluate_dataset_three_year.py','eval_weekly_architecture.py','r1111_common.py','score_dataset_standard.py',
        'eval_dataset_experiments.py','ensemble_best_window.py')]
    paths += [Path(spec[k]) for k in ('validation_scores','test_scores','lock')]
    paths += [Path(spec[k]).with_suffix('.json') for k in ('validation_scores','test_scores')]
    paths += [run/name for name in ('config.yaml','preprocessing.json','training_state.pt','distribution.json','train_verification.json','training_protocol.json')]
    paths += [run/f'epoch_{e}.pt' for e in range(1,9)]
    for directory in (q.TRAIN,q.STANDARD/'validation',q.STANDARD/'history'):
        manifest=q.read(directory/'manifest.json');paths.append(directory/'manifest.json')
        for name,digest in manifest['files'].items():
            assert q.sha(directory/name)==digest,name
            paths.append(directory/name)
    configs=[]
    for seed in SEEDS:
        for arm in ARMS:
            if (seed,arm)==(42,'P6'):
                continue
            derived=dict(cfg,seed=seed)
            if arm!=ARMS[0]:
                derived.update(optimizer='muon',temporal_ffn_activation='squared_relu')
            assert {k:v for k,v in derived.items() if k not in ('seed','optimizer','temporal_ffn_activation')}=={k:v for k,v in cfg.items() if k not in ('seed','optimizer','temporal_ffn_activation')}
            target=OUT/f'seed{seed}'/f'{arm}.yaml';target.parent.mkdir(parents=True,exist_ok=True)
            text=yaml.safe_dump(derived,sort_keys=False)
            if target.exists():assert target.read_text(encoding='utf8')==text
            else:target.write_text(text,encoding='utf8')
            configs.append(str(target));paths.append(target)
    base=OUT/'base_dev.yaml';text=yaml.safe_dump(cfg,sort_keys=False)
    if base.exists():assert base.read_text(encoding='utf8')==text
    else:base.write_text(text,encoding='utf8')
    paths.append(base)
    manifest=dict(files={str(p):q.sha(p) for p in sorted(set(paths))},original=spec,configs=configs,
        source=str(SRC),source_parity='cpu exact parameters/outputs/loss/gradients/AdamW update',seeds=list(SEEDS),
        arms=list(ARMS),epochs=8,new_fits=9,dependencies=[str(p) for p in DEPENDENCIES])
    q.immutable(OUT/'input_manifest.json',manifest)
    q.immutable(OUT/'rule_lock.json',dict(seeds=list(SEEDS),arms=list(ARMS),epochs=8,new_fits=9,
        retained_within_group_pair_weight=.1,selection='full153 validation leg Sharpe, earlier tie, raw-unit win3 fusion',
        ensemble='equal complete common-pool ranks; integer Borda; symbol ties; common final long exclusion',
        fees=[[10,.0835],[30,.12]],dependencies=[str(p) for p in DEPENDENCIES]))
    return manifest


def wait_dependencies():
    while True:
        pending=[]
        for dependency in DEPENDENCIES:
            note=q.read(dependency/'state.json') if (dependency/'state.json').is_file() else dict(status='missing')
            if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):
                raise RuntimeError(f'dependency did not pass: {dependency}: {note}')
            if note['status']!='complete':
                pending.append(dict(path=str(dependency),status=note['status']))
                continue
            marker_path=dependency/('report/complete.json' if dependency.name=='anchor_linear_seeds_v1' else 'complete.json')
            marker=q.read(marker_path)
            assert marker['status']=='complete'
            hashes=marker['evidence_sha256'] if dependency.name=='anchor_linear_seeds_v1' else marker['artifacts']
            for name,digest in hashes.items():
                path=Path(name) if Path(name).is_absolute() else dependency/name
                assert q.sha(path)==digest,path
        if not pending:return
        q.state('waiting_dependencies',pending=pending)
        time.sleep(30)


def run(manifest):
    bind()
    with q.exclusive(OUT/'supervisor.lock'):
        wait_dependencies();q.verify(manifest)
        specs=[manifest['original']]
        reference=torch.load(Path(manifest['original']['run'])/'training_state.pt',map_location='cpu',weights_only=True)
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            for config in manifest['configs']:
                path=Path(config);cfg=yaml.safe_load(path.read_text(encoding='utf8'))
                seed=cfg['seed'];arm=path.stem;base=path.parent
                target=base/'runs'/f'research_{arm}_F0_s{seed}_a1'
                q.verify(manifest);q.state('training',arm=arm,seed=seed,run=str(target))
                resume=(target/'training_state.pt').is_file()
                saved=torch.load(target/'training_state.pt',map_location='cpu',weights_only=True) if resume else None
                if saved is None or saved['completed_epochs']!=8 or not (target/'resources.json').is_file():
                    q.command('run_weekly_architecture.py','train','--root',OUT,'--dev-data',q.TRAIN,
                        '--cfg',path,'--run',target,'--device','cuda',*(['--resume'] if resume else []))
                saved=torch.load(target/'training_state.pt',map_location='cpu',weights_only=True)
                assert saved['completed_epochs']==8 and json.loads(saved['config_json'])==cfg
                for key in ('data','auxiliary','runtime'):
                    assert saved['identity'][key]==reference['identity'][key],(arm,seed,key)
                assert saved['identity']['source']=={p.name:q.sha(p) for p in sorted((SRC/'src/quant_mvp').glob('*.py'))}
                assert q.read(target/'train_verification.json')==q.read(Path(manifest['original']['run'])/'train_verification.json')
                spec=dict(arm=arm,seed=seed,run=str(target),validation_scores=str(base/'scores'/arm/'validation.parquet'),
                    test_scores=str(base/'scores'/arm/'test.parquet'),lock=str(base/'selections'/arm/'lock.json'))
                q.state('locking_validation',arm=arm,seed=seed)
                if not Path(spec['validation_scores']).exists():
                    q.command('score_dataset_standard.py','validation','--run',target,'--snapshot',q.STANDARD/'validation',
                        '--out',spec['validation_scores'],'--device','cuda')
                if not Path(spec['lock']).exists():
                    q.command('evaluate_dataset_three_year.py','select','--run',target,'--scores',spec['validation_scores'],
                        '--snapshot',q.STANDARD/'validation','--out',Path(spec['lock']).parent,'--tape',q.TAPE,
                        '--eligibility',q.TAPE.with_name('eligibility.parquet'))
                q.verify_scores(spec,'validation');specs.append(spec)
            assert len(specs)==10
            q.immutable(OUT/'validation_locks.json',{f"{s['seed']}/{s['arm']}":q.sha(s['lock']) for s in specs})
            for spec in specs:
                q.verify(manifest)
                if not Path(spec['test_scores']).exists():
                    q.state('scoring_history',arm=spec['arm'],seed=spec['seed'])
                    q.command('score_dataset_standard.py','test','--run',spec['run'],'--snapshot',q.STANDARD/'history',
                        '--lock',spec['lock'],'--out',spec['test_scores'],'--device','cuda')
                q.verify_scores(spec,'test')
        q.immutable(OUT/'specs.json',specs);q.verify(manifest);q.state('reporting')
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/report_p6_muon_seeds.py')],cwd=ROOT,check=True)
        q.verify(manifest);assert q.read(OUT/'report/complete.json')['status']=='complete';q.state('complete')


def self_check():
    bind();cpu_parity()
    saved=DEPENDENCIES
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary)
        with q.exclusive(folder/'lock'):
            try:
                with q.exclusive(folder/'lock'):pass
            except RuntimeError:pass
            else:raise AssertionError('duplicate lock accepted')
        (folder/'lock').write_text(json.dumps(dict(task='foreign')),encoding='utf8')
        try:
            with q.exclusive(folder/'lock'):pass
        except RuntimeError:pass
        else:raise AssertionError('foreign lock accepted')
        assert q.read(folder/'lock')['task']=='foreign'
        globals()['DEPENDENCIES']=(folder/'anchor_linear_seeds_v1',folder/'bce_backbone_factor_v1')
        try:
            for dependency in DEPENDENCIES:
                q.write(dependency/'state.json',dict(status='complete'))
                q.write(dependency/'artifact.json',{})
                hashes={str(dependency/'artifact.json'):q.sha(dependency/'artifact.json')}
                q.write(dependency/('report/complete.json' if dependency.name=='anchor_linear_seeds_v1' else 'complete.json'),
                    dict(status='complete',evidence_sha256=hashes,artifacts=hashes))
            wait_dependencies()
            q.write(DEPENDENCIES[0]/'artifact.json',dict(changed=True))
            try:wait_dependencies()
            except AssertionError:pass
            else:raise AssertionError('changed dependency accepted')
            q.write(DEPENDENCIES[0]/'state.json',dict(status='failed'))
            try:wait_dependencies()
            except RuntimeError:pass
            else:raise AssertionError('failed dependency accepted')
        finally:globals()['DEPENDENCIES']=saved
    q.write(OUT/'queue_selfcheck.json',dict(status='pass',runner_sha256=q.sha(Path(__file__)),
        checks=['CPU P6 old/frozen active-path parity','duplicate lock rejected','foreign lock unchanged',
                'two completed dependencies accepted','changed dependency rejected','failed dependency rejected']))
    print('P6 source parity and queue self-check passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();bind()
    try:
        if args.self_check:self_check()
        else:
            manifest=prepare()
            if args.run:run(manifest)
            else:print('P6 prepared; nine matched eight-epoch fits queued, no GPU use',flush=True)
    except Exception as error:
        if args.run:q.state('failed',error=repr(error))
        raise
