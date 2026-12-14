"""Queued DyT x sparse cross-section x explicit-sign follow-up."""
import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

import run_p4_muon_seeds as q

ROOT = q.ROOT
OUT = ROOT/'outputs/dyt_cs_followup_v1'
PARENT = ROOT/'outputs/dyt_cs_v1'
SOURCE = OUT/'frozen_source'
PROTOCOL = ROOT/'docs/research_20261201_dyt_cs_followup_protocol.md'
SEEDS = (42, 43, 44)
CONTROL_ARMS = ('BASE', 'DYT_LN', 'SELF', 'ENTMAX15')
NEW_ARMS = ('DYT_SELF', 'DYT_ENTMAX15', 'ENTMAX15_SIGNMAG', 'DYT_ENTMAX15_SIGNMAG')
SETTINGS = {
    'DYT_SELF': ('dyt_ln', 'self'),
    'DYT_ENTMAX15': ('dyt_ln', 'entmax15'),
    'ENTMAX15_SIGNMAG': ('layernorm', 'entmax15_signmag'),
    'DYT_ENTMAX15_SIGNMAG': ('dyt_ln', 'entmax15_signmag'),
}
PREDECESSOR = ROOT/'outputs/pretrained_old_bce128_v1/state.json'


def bind():
    q.OUT, q.SRC = OUT, SOURCE


def freeze_base_dev():
    source = PARENT/'base_dev.yaml'
    target = OUT/'base_dev.yaml'
    assert source.is_file()
    if target.exists():
        assert q.sha(target) == q.sha(source)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return target


def prepare():
    bind()
    assert PROTOCOL.is_file() and (PARENT/'frozen_source').is_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    basefile = freeze_base_dev()
    if not SOURCE.exists():
        shutil.copytree(PARENT/'frozen_source', SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(ROOT/'src/quant_mvp/cross_section.py', SOURCE/'src/quant_mvp/cross_section.py')
    assert q.sha(SOURCE/'src/quant_mvp/cross_section.py') == q.sha(ROOT/'src/quant_mvp/cross_section.py')
    configs = []
    parent = ROOT/'outputs/p6_muon_seeds_v1'
    parent_files = []
    for seed in SEEDS:
        run = parent/f'seed{seed}/runs/research_P6_MUON_SQRELU_F0_s{seed}_a1'
        parent_cfg = run/'config.yaml'
        cfg = yaml.safe_load(parent_cfg.read_text(encoding='utf8'))
        assert cfg['epochs'] == 8 and cfg['within_group_pair_weight'] == .1
        parent_files += [parent_cfg, run/'preprocessing.json']
        for arm in NEW_ARMS:
            norm, mapping = SETTINGS[arm]
            derived = dict(cfg, model_type='financial_return_v2_cs',
                           stock_norm_variant=norm, financial_cs_mapping=mapping)
            path = OUT/f'configs/{arm}_s{seed}.yaml'
            path.parent.mkdir(parents=True, exist_ok=True)
            text = yaml.safe_dump(derived, sort_keys=False)
            if path.exists():
                assert path.read_text(encoding='utf8') == text
            else:
                path.write_text(text, encoding='utf8')
            configs.append(dict(arm=arm, seed=seed, config=str(path)))
    files = [PROTOCOL, Path(__file__), ROOT/'scripts/report_dyt_cs_followup.py',
             ROOT/'scripts/check_dyt_cs_followup.py', PARENT/'input_manifest.json',
             PARENT/'rule_lock.json', PARENT/'preflight.json', basefile, *parent_files]
    files += list(SOURCE.rglob('*.py')) + list((OUT/'configs').glob('*.yaml'))
    for folder in (q.TRAIN, q.STANDARD/'validation', q.STANDARD/'history'):
        snapshot = q.read(folder/'manifest.json')
        files.append(folder/'manifest.json')
        for name, digest in snapshot['files'].items():
            assert q.sha(folder/name) == digest
            files.append(folder/name)
    files += [q.TAPE, q.TAPE.with_name('eligibility.parquet')]
    manifest = dict(files={str(p): q.sha(p) for p in sorted(set(files))},
                    configs=configs, seeds=list(SEEDS), controls=list(CONTROL_ARMS),
                    new_arms=list(NEW_ARMS))
    q.immutable(OUT/'input_manifest.json', manifest)
    q.immutable(OUT/'rule_lock.json', dict(
        epochs=8, seeds=list(SEEDS), controls=list(CONTROL_ARMS), new_arms=list(NEW_ARMS),
        selection='153 validation weeks, separate leg net Sharpe, earlier tie, raw-unit win3',
        costs=[[10, .0835], [30, .12]],
        history='all new locks before scoring; exposed historical recheck',
        extensions='none; no automatic depth/top-p/multimax/industry replacement expansion'))
    return manifest


def freeze_controls():
    specs = q.read(PARENT/'specs.json')
    controls = [s for s in specs if s['arm'] in CONTROL_ARMS]
    expected = {(arm, seed) for arm in CONTROL_ARMS for seed in SEEDS}
    assert {(s['arm'], s['seed']) for s in controls} == expected
    files = [PARENT/'specs.json', PARENT/'validation_locks.json', PARENT/'input_manifest.json',
             PARENT/'rule_lock.json', PARENT/'preflight.json']
    for spec in controls:
        q.verify_scores(spec, 'validation')
        q.verify_scores(spec, 'test')
        run = Path(spec['run'])
        files += [Path(spec['validation_scores']), Path(spec['validation_scores']).with_suffix('.json'),
                  Path(spec['test_scores']), Path(spec['test_scores']).with_suffix('.json'), Path(spec['lock']),
                  run/'config.yaml', run/'preprocessing.json', run/'distribution.json',
                  run/'training_metrics.csv', run/'training_state.pt']
        files += [run/f'epoch_{epoch}.pt' for epoch in range(1, 9)]
    manifest = {'files': {str(p): q.sha(p) for p in sorted(set(files))}}
    q.immutable(OUT/'control_manifest.json', manifest)
    q.immutable(OUT/'control_specs.json', controls)
    return controls, manifest


def process_alive(pid):
    if os.name == 'nt':
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def wait_predecessor():
    """Keep the already-queued GPU batch ahead of this later request."""
    while PREDECESSOR.exists():
        note = q.read(PREDECESSOR)
        if note['status'] != 'waiting_gpu':
            return
        if not process_alive(note['pid']) and q.read(PARENT/'state.json')['status'] in ('complete', 'failed'):
            return
        q.state('waiting_predecessor', predecessor=note)
        time.sleep(30)


def run(manifest):
    bind()
    with q.exclusive(OUT/'supervisor.lock'):
        freeze_base_dev()
        wait_predecessor()
        with q.exclusive(q.DATA/'gpu.lock', wait=True):
            q.verify(manifest)
            controls, control_manifest = freeze_controls()
            q.state('preflight', total_new_fits=12)
            subprocess.run([sys.executable, '-u', str(ROOT/'scripts/check_dyt_cs_followup.py')],
                           cwd=ROOT, check=True)
            assert q.read(OUT/'preflight.json')['status'] == 'pass'
            specs = list(controls)
            for item in manifest['configs']:
                q.verify(manifest)
                q.verify(control_manifest)
                arm, seed = item['arm'], item['seed']
                target = OUT/'runs'/f'research_{arm}_F0_s{seed}_a1'
                cfg = Path(item['config'])
                state_path = target/'training_state.pt'
                saved = torch.load(state_path, map_location='cpu', weights_only=True) if state_path.exists() else None
                q.state('training', arm=arm, seed=seed, run=str(target), total_new_fits=12)
                if saved is None or saved['completed_epochs'] < 8 or not (target/'resources.json').exists():
                    q.command('run_weekly_architecture.py', 'train', '--root', OUT, '--dev-data', q.TRAIN,
                              '--cfg', cfg, '--run', target, '--device', 'cuda',
                              *(['--resume'] if saved else []))
                saved = torch.load(state_path, map_location='cpu', weights_only=True)
                assert saved['completed_epochs'] == 8
                spec = dict(arm=arm, seed=seed, run=str(target),
                    validation_scores=str(OUT/f'scores/{arm}_s{seed}/validation.parquet'),
                    test_scores=str(OUT/f'scores/{arm}_s{seed}/test.parquet'),
                    lock=str(OUT/f'selections/{arm}_s{seed}/lock.json'))
                q.state('validation', arm=arm, seed=seed)
                if not Path(spec['validation_scores']).exists():
                    q.command('score_dataset_standard.py', 'validation', '--run', target,
                              '--snapshot', q.STANDARD/'validation', '--out', spec['validation_scores'],
                              '--device', 'cuda')
                if not Path(spec['lock']).exists():
                    q.command('evaluate_dataset_three_year.py', 'select', '--run', target,
                              '--scores', spec['validation_scores'], '--snapshot', q.STANDARD/'validation',
                              '--out', Path(spec['lock']).parent, '--tape', q.TAPE,
                              '--eligibility', q.TAPE.with_name('eligibility.parquet'))
                q.verify_scores(spec, 'validation')
                specs.append(spec)
            new_specs = [s for s in specs if s['arm'] in NEW_ARMS]
            q.immutable(OUT/'validation_locks.json',
                        {f"{s['arm']}/{s['seed']}": q.sha(s['lock']) for s in new_specs})
            q.immutable(OUT/'specs.json', specs)
            for spec in new_specs:
                q.verify(manifest)
                q.verify(control_manifest)
                q.state('scoring_history', arm=spec['arm'], seed=spec['seed'])
                if not Path(spec['test_scores']).exists():
                    q.command('score_dataset_standard.py', 'test', '--run', spec['run'],
                              '--snapshot', q.STANDARD/'history', '--lock', spec['lock'],
                              '--out', spec['test_scores'], '--device', 'cuda')
                q.verify_scores(spec, 'test')
        q.state('reporting')
        subprocess.run([sys.executable, str(ROOT/'scripts/report_dyt_cs_followup.py')], cwd=ROOT, check=True)
        q.verify(manifest)
        assert q.read(OUT/'report/complete.json')['status'] == 'complete'
        q.state('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    bind()
    try:
        frozen = prepare()
        if args.run:
            run(frozen)
        else:
            print('prepared, 12 fits, no training started')
    except Exception as error:
        q.state('failed', error=repr(error))
        raise
