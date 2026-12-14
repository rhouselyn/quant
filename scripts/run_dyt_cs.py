"""Frozen first-stage DyT/weekly cross-sectional experiment, three paired seeds."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
import torch

import run_p4_muon_seeds as q

ROOT = q.ROOT
OUT = ROOT/'outputs/dyt_cs_v1'
SOURCE = OUT/'frozen_source'
SEEDS = (42, 43, 44)
ARMS = ('BASE', 'DYT_LN', 'SELF', 'SOFTMAX', 'ENTMAX15')
PROTOCOL = ROOT/'docs/research_20261201_dyt_cs_protocol.md'


def bind():
    q.OUT, q.SRC = OUT, SOURCE


def prepare():
    bind()
    assert PROTOCOL.is_file()
    OUT.mkdir(parents=True, exist_ok=True)
    # Freeze the existing Muon training engine; modify only the two model files.
    if not SOURCE.exists():
        shutil.copytree(ROOT/'outputs/optimizer_activation_v1/frozen_source', SOURCE,
                        ignore=shutil.ignore_patterns('__pycache__'))
        for name in ('financial_return.py', 'cross_section.py'):
            shutil.copy2(ROOT/'src/quant_mvp'/name, SOURCE/'src/quant_mvp'/name)
    parent = ROOT/'outputs/p6_muon_seeds_v1'
    specs = []
    configs = []
    for seed in SEEDS:
        base = parent/f'seed{seed}'
        run = base/'runs'/f'research_P6_MUON_SQRELU_F0_s{seed}_a1'
        cfg = yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
        assert cfg['epochs'] == 8 and cfg['within_group_pair_weight'] == .1
        specs.append(dict(arm='BASE', seed=seed, run=str(run),
            validation_scores=str(base/'scores/P6_MUON_SQRELU/validation.parquet'),
            test_scores=str(base/'scores/P6_MUON_SQRELU/test.parquet'),
            lock=str(base/'selections/P6_MUON_SQRELU/lock.json')))
        for arm in ARMS[1:]:
            derived = dict(cfg, model_type='financial_return_v2_cs',
                stock_norm_variant='dyt_ln' if arm=='DYT_LN' else 'layernorm',
                financial_cs_mapping={'SELF':'self','SOFTMAX':'softmax','ENTMAX15':'entmax15'}.get(arm,'none'))
            path = OUT/f'configs/{arm}_s{seed}.yaml'
            path.parent.mkdir(parents=True, exist_ok=True)
            text = yaml.safe_dump(derived, sort_keys=False)
            if path.exists():
                assert path.read_text(encoding='utf8') == text
            else:
                path.write_text(text, encoding='utf8')
            configs.append(dict(arm=arm,seed=seed,config=str(path)))
    basefile = OUT/'base_dev.yaml'
    if not basefile.exists():
        basefile.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf8')
    files = [PROTOCOL, Path(__file__), ROOT/'scripts/report_dyt_cs.py', ROOT/'scripts/check_dyt_cs.py',
             ROOT/'scripts/run_p4_muon_seeds.py', basefile]
    files += list(SOURCE.rglob('*.py')) + list((OUT/'configs').glob('*.yaml'))
    files += list((ROOT/'scripts').glob('*.py'))
    files += [OUT/'preflight.json']
    for folder in (q.TRAIN,q.STANDARD/'validation',q.STANDARD/'history'):
        manifest = q.read(folder/'manifest.json')
        files.append(folder/'manifest.json')
        for name, digest in manifest['files'].items():
            assert q.sha(folder/name) == digest
            files.append(folder/name)
    files += [q.TAPE,q.TAPE.with_name('eligibility.parquet')]
    for spec in specs:
        for key in ('validation_scores','test_scores','lock'):
            assert Path(spec[key]).exists(), spec[key]
            files.append(Path(spec[key]))
        files += [Path(spec['run'])/name for name in ('config.yaml','preprocessing.json','training_state.pt')]
        files += [Path(spec['run'])/f'epoch_{e}.pt' for e in range(1,9)]
    manifest = dict(files={str(p):q.sha(p) for p in sorted(set(files))},
                    configs=configs, baselines=specs, seeds=list(SEEDS), arms=list(ARMS))
    q.immutable(OUT/'input_manifest.json',manifest)
    q.immutable(OUT/'rule_lock.json',dict(epochs=8,seeds=list(SEEDS),arms=list(ARMS),
        selection='153 validation weeks, separate leg net Sharpe, earlier tie, raw-unit win3',
        costs=[[10,.0835],[30,.12]],history='all locks before scoring; exposed historical recheck',
        extensions='none; no automatic depth/mapping/sign/optimizer expansion'))
    return manifest


def run(manifest):
    bind()
    assert q.read(OUT/'preflight.json')['status']=='pass'
    with q.exclusive(OUT/'supervisor.lock'):
        with q.exclusive(q.DATA/'gpu.lock',wait=True):
            specs = list(manifest['baselines'])
            for item in manifest['configs']:
                q.verify(manifest)
                arm, seed = item['arm'],item['seed']
                run = OUT/'runs'/f'research_{arm}_F0_s{seed}_a1'
                cfg = Path(item['config'])
                state_path = run/'training_state.pt'
                saved = torch.load(state_path,map_location='cpu',weights_only=True) if state_path.exists() else None
                q.state('training',arm=arm,seed=seed,run=str(run),total_new_fits=12)
                if saved is None or saved['completed_epochs'] < 8 or not (run/'resources.json').exists():
                    q.command('run_weekly_architecture.py','train','--root',OUT,'--dev-data',q.TRAIN,
                              '--cfg',cfg,'--run',run,'--device','cuda',*(['--resume'] if saved else []))
                saved = torch.load(state_path,map_location='cpu',weights_only=True)
                assert saved['completed_epochs']==8
                spec = dict(arm=arm,seed=seed,run=str(run),
                    validation_scores=str(OUT/f'scores/{arm}_s{seed}/validation.parquet'),
                    test_scores=str(OUT/f'scores/{arm}_s{seed}/test.parquet'),
                    lock=str(OUT/f'selections/{arm}_s{seed}/lock.json'))
                q.state('validation',arm=arm,seed=seed)
                if not Path(spec['validation_scores']).exists():
                    q.command('score_dataset_standard.py','validation','--run',run,'--snapshot',q.STANDARD/'validation',
                              '--out',spec['validation_scores'],'--device','cuda')
                if not Path(spec['lock']).exists():
                    q.command('evaluate_dataset_three_year.py','select','--run',run,'--scores',spec['validation_scores'],
                              '--snapshot',q.STANDARD/'validation','--out',Path(spec['lock']).parent,
                              '--tape',q.TAPE,'--eligibility',q.TAPE.with_name('eligibility.parquet'))
                q.verify_scores(spec,'validation')
                specs.append(spec)
            q.immutable(OUT/'validation_locks.json',{f"{s['arm']}/{s['seed']}":q.sha(s['lock']) for s in specs})
            q.immutable(OUT/'specs.json',specs)
            for spec in specs:
                q.verify(manifest)
                if spec['arm']=='BASE':
                    continue
                q.state('scoring_history',arm=spec['arm'],seed=spec['seed'])
                if not Path(spec['test_scores']).exists():
                    q.command('score_dataset_standard.py','test','--run',spec['run'],'--snapshot',q.STANDARD/'history',
                              '--lock',spec['lock'],'--out',spec['test_scores'],'--device','cuda')
                q.verify_scores(spec,'test')
        q.state('reporting')
        subprocess.run([sys.executable,str(ROOT/'scripts/report_dyt_cs.py')],cwd=ROOT,check=True)
        q.verify(manifest)
        assert q.read(OUT/'report/complete.json')['status']=='complete'
        q.state('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    bind()
    try:
        manifest=prepare()
        if args.run:
            run(manifest)
        else:
            print('prepared, 12 fits, no training started')
    except Exception as error:
        q.state('failed',error=repr(error))
        raise
