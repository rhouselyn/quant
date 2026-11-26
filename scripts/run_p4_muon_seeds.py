"""Queued paired P4 optimizer replicas; reuse audited discovery seed42."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/p4_muon_seeds_v1'
OLD = ROOT / 'outputs/optimizer_activation_v1'
SRC = OLD / 'frozen_source'
DATA = ROOT / 'outputs/dataset_v2'
STANDARD = DATA / 'standard_v1/snapshots'
TRAIN = DATA / 'snapshots/BQ_F0_r2'
TAPE = DATA / 'replay_inputs_full/raw_open.parquet'
DEPENDENCY = ROOT / 'outputs/backbone_ranknet_seeds_v1'
PROTOCOL = ROOT / 'docs/research_20261119_p4_muon_seeds_protocol.md'
SEEDS = (42, 43, 44, 45, 46)
ARMS = ('P4', 'P4_MUON_SQRELU')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def immutable(path, value):
    if path.exists():
        assert read(path) == value, path
    else:
        write(path, value)


def state(status, **values):
    note = dict(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **values)
    write(OUT / 'state.json', note)
    print(note, flush=True)


def discovery():
    base = next(r for r in read(ROOT / 'outputs/finance_faithful_v1/catalog.json')['members'] if r['arm'] == 'P4')
    records = {'P4': {k: base[k] for k in ('run', 'validation_scores', 'test_scores', 'lock')}}
    arm = ARMS[1]
    records[arm] = dict(run=str(OLD / 'runs' / f'research_{arm}_F0_s42_a1'),
        validation_scores=str(OLD / 'recovery_v1/scores' / arm / 'validation.parquet'),
        test_scores=str(OLD / 'recovery_v1/scores' / arm / 'test.parquet'),
        lock=str(OLD / 'recovery_v1/selections' / arm / 'lock.json'))
    return records


def verify_scores(spec, phase):
    run = Path(spec['run'])
    path = Path(spec['validation_scores' if phase == 'validation' else 'test_scores'])
    meta, lock = read(path.with_suffix('.json')), read(spec['lock'])
    epochs = list(range(1, 9)) if phase == 'validation' else lock['epochs']
    assert (lock['seed'], lock['budget'], lock['validation_weeks'], lock['cost_bps'], lock['borrow_annual']) == (
        spec['seed'], 8, 153, 10, .0835)
    assert lock['validation_scores_sha256'] == sha(spec['validation_scores'])
    for key, name in (('config_sha256','config.yaml'), ('preprocessing_sha256','preprocessing.json')):
        assert meta[key] == lock[key] == sha(run / name)
    assert lock['tape_sha256'] == sha(TAPE)
    assert meta['stage'] == phase and meta['scores_sha256'] == sha(path) and meta['epochs'] == epochs
    directory = STANDARD / ('validation' if phase == 'validation' else 'history')
    assert meta['snapshot_id'] == read(directory / 'manifest.json')['snapshot_id']
    expected = {}
    for e in range(1,9):
        checkpoint = run / f'epoch_{e}.pt'
        if checkpoint.exists():
            expected[str(e)] = sha(checkpoint)
        else:
            assert spec['seed'] == 42 and spec['arm'] == ARMS[1], checkpoint
            cleanup = [json.loads(line) for line in (ROOT/'outputs/storage_cleanup_20261119/actions.jsonl').read_text(encoding='utf8').splitlines()]
            matching = [row for row in cleanup if row['action']=='delete_weights'
                        and Path(row['path']) == checkpoint.relative_to(ROOT)]
            assert len(matching)==1, checkpoint
            expected[str(e)] = matching[0]['sha256']
    assert meta['checkpoint_sha256'] == {str(e): expected[str(e)] for e in epochs}
    assert lock['checkpoint_sha256'] == {str(e): expected[str(e)] for e in lock['epochs']}
    if phase == 'test':
        assert meta['lock_sha256'] == sha(spec['lock'])


def prepare():
    frozen = read(OLD / 'frozen_manifest.json')['frozen_files']
    for name, digest in frozen.items():
        assert sha(SRC / name) == digest, name
    assert read(OLD / 'cpu_selfcheck.json')['status'] == 'passed'
    assert read(OLD / 'cuda_selfcheck.json')['status'] == 'passed'
    records = discovery()
    configs = {arm: yaml.safe_load((Path(r['run']) / 'config.yaml').read_text(encoding='utf8'))
               for arm, r in records.items()}
    assert configs[ARMS[1]] == dict(configs['P4'], optimizer='muon', temporal_ffn_activation='squared_relu')
    cfg = configs['P4']
    assert (cfg['seed'], cfg['epochs'], cfg['batch_size'], cfg['learning_rate']) == (42, 8, 16, .0008)
    assert cfg['fit_cutoff'] == '2018-01-01T00:00:00+08:00'
    assert not any(cfg.get(k) for k in ('random_pair_weight','within_group_pair_weight','portfolio_auxiliary'))
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / 'base_dev.yaml'
    payload = yaml.safe_dump(cfg, sort_keys=False)
    if base.exists():
        assert base.read_text(encoding='utf8') == payload
    else:
        base.write_text(payload, encoding='utf8')
    paths = [PROTOCOL, Path(__file__), ROOT / 'scripts/report_p4_muon_seeds.py',
             OLD / 'frozen_manifest.json', OLD / 'cpu_selfcheck.json', OLD / 'cuda_selfcheck.json', base,
             TAPE, TAPE.with_name('eligibility.parquet'),
             OLD / 'recovery_v1/comparison/metrics.csv', ROOT / 'outputs/finance_faithful_v1/report/metrics.csv']
    # Bind all frozen executable dependencies, rather than trusting the manifest's existence.
    paths += [SRC / name for name in frozen]
    paths += [ROOT / 'scripts' / name for name in (
        'report_rolling_anchor_seeds.py','replay_tail_rerank.py','replay_longshort_prediction.py',
        'replay_industry_mlp.py','replay_industry_allocation.py','replay_kit_risk.py',
        'evaluate_dataset_three_year.py','eval_weekly_architecture.py','r1111_common.py',
        'score_dataset_standard.py','eval_dataset_experiments.py','ensemble_best_window.py')]
    for directory in (TRAIN, STANDARD / 'validation', STANDARD / 'history'):
        manifest = read(directory / 'manifest.json')
        paths += [directory / 'manifest.json']
        for name, digest in manifest['files'].items():
            path = directory / name
            assert sha(path) == digest, path
            paths.append(path)
    identities = {}
    archived = {}
    for arm, record in records.items():
        spec = dict(record, arm=arm, seed=42)
        run = Path(record['run'])
        if (run/'training_state.pt').exists():
            saved = torch.load(run / 'training_state.pt', map_location='cpu', weights_only=True)
            assert saved['completed_epochs'] == 8 and json.loads(saved['config_json']) == configs[arm]
            identities[arm] = saved['identity']
        else:
            assert arm == ARMS[1]
            cleanup_path = ROOT/'outputs/storage_cleanup_20261119/actions.jsonl'
            cleanup = [json.loads(line) for line in cleanup_path.read_text(encoding='utf8').splitlines()]
            deleted = [r for r in cleanup if r['action']=='delete_weights' and Path(r['path']).parent==run.relative_to(ROOT)]
            assert {Path(r['path']).name for r in deleted}.issuperset({'training_state.pt',*[f'epoch_{e}.pt' for e in range(1,9)]})
            archived[arm] = dict(reason='2026-11-19 storage cleanup; reuse locked archived scores only',deleted=deleted)
            paths += [cleanup_path,run/'train_verification.json',run/'training_protocol.json',run/'training_metrics.csv']
        verify_scores(spec, 'validation')
        verify_scores(spec, 'test')
        paths += [Path(record[k]) for k in ('validation_scores','test_scores','lock')]
        paths += [Path(record[k]).with_suffix('.json') for k in ('validation_scores','test_scores')]
        paths += [run / n for n in ('config.yaml','preprocessing.json','distribution.json')]
        paths += [p for p in [run/'training_state.pt',*[run/f'epoch_{e}.pt' for e in range(1,9)]] if p.exists()]
        for seed in SEEDS[1:]:
            target = OUT / f'seed{seed}' / f'{arm}.yaml'
            target.parent.mkdir(parents=True, exist_ok=True)
            text = yaml.safe_dump(dict(configs[arm], seed=seed), sort_keys=False)
            if target.exists():
                assert target.read_text(encoding='utf8') == text
            else:
                target.write_text(text, encoding='utf8')
            paths.append(target)
    if ARMS[1] in identities:
        for key in ('data','auxiliary','runtime'):
            assert identities['P4'][key] == identities[ARMS[1]][key], key
    # The deleted discovery weights are not needed for rank replay; their score hashes remain bound.
    assert read(Path(records['P4']['run'])/'train_verification.json') == read(Path(records[ARMS[1]]['run'])/'train_verification.json')
    manifest = dict(files={str(p):sha(p) for p in sorted(set(paths))}, discovery=records,
                    source=str(SRC), seeds=list(SEEDS), arms=list(ARMS), epochs=8, archived_discovery=archived)
    immutable(OUT / 'input_manifest.json', manifest)
    immutable(OUT / 'rule_lock.json', dict(seeds=list(SEEDS), arms=list(ARMS), epochs=8,
        selection='validation full153 leg netSharpe then raw mu three-epoch mean',
        ensemble='equal full normalized ranks; integer sum; symbol tie; common final long exclusion',
        fees=[[10,.0835],[30,.12]], dependency=str(DEPENDENCY)))
    return manifest


def verify(manifest):
    for name, digest in manifest['files'].items():
        assert sha(name) == digest, name


def command(script, *args):
    argv = [sys.executable, '-u', str(SRC / 'scripts' / script), *map(str,args)]
    print(json.dumps(argv), flush=True)
    environ = os.environ.copy()
    environ['PYTHONPATH'] = os.pathsep.join([str(SRC/'src'), str(SRC/'scripts')])
    subprocess.run(argv, cwd=ROOT, env=environ, check=True)


def wait_dependency():
    while True:
        note = read(DEPENDENCY / 'state.json')
        if note['status'] in ('failed','halted','dependency_failed','complete_with_failures'):
            raise RuntimeError(f'dependency did not pass: {note}')
        if note['status'] == 'complete':
            marker = read(DEPENDENCY / 'complete.json')
            for name, digest in marker['input_hashes'].items():
                assert sha(DEPENDENCY/name) == digest, name
            return
        state('waiting_dependency', dependency=note)
        time.sleep(30)


@contextmanager
def exclusive(path, wait=False):
    token = dict(pid=os.getpid(), task=OUT.name, started_at=datetime.now(timezone.utc).isoformat())
    while True:
        try:
            with path.open('x', encoding='utf8') as handle:
                json.dump(token, handle)
            break
        except FileExistsError:
            if not wait:
                raise RuntimeError(f'active or stale supervisor lock requires inspection: {path}')
            state('waiting_gpu', owner=path.read_text(encoding='utf8'))
            time.sleep(30)
    try:
        yield
    finally:
        if path.exists() and read(path) == token:
            path.unlink()


def run(manifest):
    with exclusive(OUT / 'supervisor.lock'):
        wait_dependency()
        verify(manifest)
        specs = [dict(record, seed=42, arm=arm) for arm,record in manifest['discovery'].items()]
        with exclusive(DATA / 'gpu.lock', wait=True):
            for seed in SEEDS[1:]:
                for arm in ARMS:
                    verify(manifest)
                    base = OUT / f'seed{seed}'
                    run = base / 'runs' / f'research_{arm}_F0_s{seed}_a1'
                    state('training', seed=seed, arm=arm, run=str(run))
                    resume = (run/'training_state.pt').is_file()
                    saved = torch.load(run/'training_state.pt',map_location='cpu',weights_only=True) if resume else None
                    if saved is None or saved['completed_epochs'] != 8 or not (run/'resources.json').is_file():
                        command('run_weekly_architecture.py','train','--root',OUT,'--dev-data',TRAIN,
                            '--cfg',base/f'{arm}.yaml','--run',run,'--device','cuda', *(['--resume'] if resume else []))
                    saved = torch.load(run/'training_state.pt',map_location='cpu',weights_only=True)
                    assert saved['completed_epochs'] == 8
                    assert json.loads(saved['config_json']) == yaml.safe_load((base/f'{arm}.yaml').read_text(encoding='utf8'))
                    reference = torch.load(Path(manifest['discovery']['P4']['run'])/'training_state.pt',map_location='cpu',weights_only=True)
                    for key in ('data','auxiliary','runtime'):
                        assert saved['identity'][key] == reference['identity'][key], (seed,arm,key)
                    assert saved['identity']['source'] == {p.name:sha(p) for p in sorted((SRC/'src/quant_mvp').glob('*.py'))}
                    spec = dict(arm=arm, seed=seed, run=str(run),
                        validation_scores=str(base/'scores'/arm/'validation.parquet'),
                        test_scores=str(base/'scores'/arm/'test.parquet'), lock=str(base/'selections'/arm/'lock.json'))
                    state('locking_validation', seed=seed, arm=arm)
                    if not Path(spec['validation_scores']).exists():
                        command('score_dataset_standard.py','validation','--run',run,'--snapshot',STANDARD/'validation',
                                '--out',spec['validation_scores'],'--device','cuda')
                    if not Path(spec['lock']).exists():
                        command('evaluate_dataset_three_year.py','select','--run',run,'--scores',spec['validation_scores'],
                            '--snapshot',STANDARD/'validation','--out',Path(spec['lock']).parent,
                            '--tape',TAPE,'--eligibility',TAPE.with_name('eligibility.parquet'))
                    verify_scores(spec, 'validation')
                    specs.append(spec)
            immutable(OUT/'validation_locks.json', {f"{s['seed']}/{s['arm']}":sha(s['lock']) for s in specs})
            for spec in specs:
                verify(manifest)
                if not Path(spec['test_scores']).exists():
                    state('scoring_history', seed=spec['seed'], arm=spec['arm'])
                    command('score_dataset_standard.py','test','--run',spec['run'],'--snapshot',STANDARD/'history',
                            '--lock',spec['lock'],'--out',spec['test_scores'],'--device','cuda')
                verify_scores(spec, 'test')
        immutable(OUT/'specs.json', specs)
        verify(manifest)
        state('reporting')
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/report_p4_muon_seeds.py')],cwd=ROOT,check=True)
        assert read(OUT/'report/complete.json')['status'] == 'complete'
        state('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    try:
        manifest = prepare()
        if args.run:
            run(manifest)
        else:
            print('prepared and inputs audited; no GPU use', flush=True)
    except Exception as error:
        if args.run:
            state('failed', error=repr(error))
        raise
