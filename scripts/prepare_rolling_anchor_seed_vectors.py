"""Seed-specific encoders and rolling OOF vectors; reuse the frozen anchor exporter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import prepare_rolling_anchor_vectors as prep
import replay_rolling_anchor_rerank as rr
from quant_mvp.training_state import require_committed_epochs
from quant_mvp.financial_return import training_anchors
from quant_mvp.hierarchy_data import arrays

OUT = ROOT / 'outputs/rolling_anchor_seeds_v1'
OLD = ROOT / 'outputs/rolling_anchor_rerank_v1'
ARMS = ('B0', 'PAIR_REPLACE')
SEEDS = (42, 43, 44, 45, 46)
TEMPLATES = {a: {2010: prep.EARLY[a], 2014: prep.MIDDLE[a], 2018: prep.FINAL[a]} for a in ARMS}


def seed_dir(seed):
    assert seed in SEEDS
    return OUT / f'seed{seed}'


def run_path(seed, arm, year):
    if seed == 42:
        return TEMPLATES[arm][year]
    audit_path = OUT / 'reuse_audit.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        assert audit['pass'] is True
        item = audit['runs'].get(f'{seed}/{arm}/{year}')
        if item:
            return Path(item['run'])
    folder = seed_dir(seed) / arm / f'encoder{year}'
    return folder / 'runs' / f'research_{arm}_F0_s{seed}_a1'


def configure(seed):
    """Bind the old exporter/validator to this seed without changing frozen sources."""
    folder = seed_dir(seed)
    folder.mkdir(parents=True, exist_ok=True)
    anchor = folder / 'anchor_keys.csv'
    if not anchor.exists():
        shutil.copyfile(OLD / 'anchor_keys.csv', anchor)
    assert rr.sha256(anchor) == rr.sha256(OLD / 'anchor_keys.csv')
    prep.OUT = rr.OUT = folder
    prep.ARMS = rr.ARMS = ARMS
    prep.EARLY = {a: run_path(seed, a, 2010) for a in ARMS}
    prep.MIDDLE = {a: run_path(seed, a, 2014) for a in ARMS}
    prep.FINAL = {a: run_path(seed, a, 2018) for a in ARMS}
    return rr


def command(script, *args):
    subprocess.run([sys.executable, '-u', str(ROOT / 'scripts' / script), *map(str, args)],
                   check=True, cwd=ROOT)


def immutable_json(path, value):
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8')) == value, str(path)
    else:
        prep.write(path, value)


def expected_config(seed, arm, year):
    cfg = prep.cfg_for(TEMPLATES[arm][year])
    assert cfg['epochs'] == 8 and cfg['seed'] == 42
    cfg['seed'] = seed
    assert pd.Timestamp(cfg['fit_cutoff']).year == year
    assert float(cfg.get('random_pair_weight', 0)) == (0 if arm == 'B0' else .5)
    assert float(cfg['rankic_weight']) == (.5 if arm == 'B0' else 0)
    return cfg


def train_encoder(seed, arm, year, device):
    assert seed != 42
    run = run_path(seed, arm, year)
    if seed in (43, 44) and arm == 'B0' and year == 2018:
        audit = json.loads((OUT / 'reuse_audit.json').read_text(encoding='utf-8'))
        item = audit['runs'][f'{seed}/{arm}/{year}']
        assert audit['pass'] is True and str(run) == item['run']
        require_committed_epochs(run, range(1, 9))
        actual, expected = prep.cfg_for(run), expected_config(seed, arm, year)
        assert {k: v for k, v in actual.items() if k != 'source_sha256'} == {
            k: v for k, v in expected.items() if k != 'source_sha256'}
        print('reuse audited complete encoder', run, flush=True)
        return
    batch = run.parent.parent
    batch.mkdir(parents=True, exist_ok=True)
    cfg = expected_config(seed, arm, year)
    for path in (batch / 'config.yaml', batch / 'base_dev.yaml'):
        if path.exists():
            assert yaml.safe_load(path.read_text(encoding='utf-8')) == cfg
        else:
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    paths = [Path(__file__), TEMPLATES[arm][year] / 'config.yaml',
             ROOT / 'scripts/run_weekly_architecture.py', Path(cfg['snapshot_manifest']),
             *sorted((ROOT / 'src/quant_mvp').glob('*.py'))]
    immutable_json(batch / 'input_manifest.json', {str(p): rr.sha256(p) for p in paths})
    if not (run / 'epoch_8.pt').exists():
        args = ['train', '--root', batch, '--dev-data', Path(cfg['cache_path']).parent,
                '--cfg', batch / 'config.yaml', '--run', run, '--device', device.type]
        if (run / 'training_state.pt').exists():
            args.append('--resume')
        command('run_weekly_architecture.py', *args)
    require_committed_epochs(run, range(1, 9))
    assert prep.cfg_for(run) == cfg
    data = arrays(cfg)
    anchors = training_anchors(cfg, data[2], data[4])
    reserve = max(cfg['temporal_horizon'], cfg['common_training_horizon'])
    cutoff = pd.Timestamp(cfg['fit_cutoff']).tz_localize(None)
    assert pd.Timestamp(data[6][anchors.max() + reserve]) < cutoff
    prep.write(batch / 'encoder_manifest.json', dict(**prep.model_identity(run), seed=seed,
               training_anchors=len(anchors), last_auxiliary_anchor=str(data[6][anchors.max() + reserve])))


def verify_scores(path, seed, arm, phase):
    run = run_path(seed, arm, 2018)
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    assert meta['stage'] == phase and meta['scores_sha256'] == rr.sha256(path)
    assert meta['config_sha256'] == rr.sha256(run / 'config.yaml')
    assert meta['preprocessing_sha256'] == rr.sha256(run / 'preprocessing.json')
    for epoch, digest in meta['checkpoint_sha256'].items():
        assert digest == rr.sha256(run / f'epoch_{epoch}.pt')
    if phase == 'test':
        lock = seed_dir(seed) / arm / 'direct_selection/lock.json'
        assert meta['lock_sha256'] == rr.sha256(lock)


def direct_scores(seed, arm, phase, device):
    folder = seed_dir(seed) / arm
    scores = folder / 'direct_scores' / f'{phase}.parquet'
    run = run_path(seed, arm, 2018)
    selection = folder / 'direct_selection'
    lock = selection / 'lock.json'
    if seed in (43, 44) and arm == 'B0':
        item = json.loads((OUT / 'reuse_audit.json').read_text(encoding='utf-8'))['runs'][f'{seed}/{arm}/2018']
        for src, dst in [(Path(item[phase]), scores), (Path(item[phase]).with_suffix('.json'), scores.with_suffix('.json')),
                         (Path(item['selection']), lock)]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert rr.sha256(src) == rr.sha256(dst)
    if not scores.exists():
        args = [phase, '--run', run, '--snapshot', rr.STANDARD / 'snapshots' /
                ('validation' if phase == 'validation' else 'history'), '--out', scores, '--device', device.type]
        if phase == 'test':
            args += ['--lock', lock]
        command('score_dataset_standard.py', *args)
    verify_scores(scores, seed, arm, phase)
    if phase == 'validation' and not lock.exists():
        command('evaluate_dataset_three_year.py', 'select', '--run', run, '--scores', scores,
                '--snapshot', rr.STANDARD / 'snapshots/validation', '--out', selection, '--tape', rr.TAPE)
    value = json.loads(lock.read_text(encoding='utf-8'))
    assert value['seed'] == seed and value['budget'] == 8 and value['validation_weeks'] == 153
    assert value['validation_scores_sha256'] == rr.sha256(folder / 'direct_scores/validation.parquet')
    assert value['config_sha256'] == rr.sha256(run / 'config.yaml')
    for epoch, digest in value['checkpoint_sha256'].items():
        assert digest == rr.sha256(run / f'epoch_{epoch}.pt')


def prepare(seed, device):
    configure(seed)
    for arm in ARMS:
        for year in (2010, 2014, 2018):
            print('encoder', seed, arm, year, flush=True)
            train_encoder(seed, arm, year, device)
        for phase in ('train', 'validation'):
            prep.export(arm, phase, device)
            rr.read_vectors(arm, phase)
        direct_scores(seed, arm, 'validation', device)


def self_check():
    assert len(SEEDS) == 5 and len(ARMS) == 2
    for seed in SEEDS:
        for arm in ARMS:
            for year in (2010, 2014, 2018):
                cfg = expected_config(seed, arm, year)
                assert cfg['seed'] == seed and cfg['epochs'] == 8
                assert pd.Timestamp(cfg['fit_cutoff']).year == year
                assert run_path(seed, arm, year) != run_path(seed, arm, 2018) or year == 2018
    print('self-check passed: five paired seeds, six encoders/seed, original budgets/objectives/cutoffs', flush=True)
