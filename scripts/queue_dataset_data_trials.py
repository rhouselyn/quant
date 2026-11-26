"""Register scoped Q1 price-volume trials without reopening deferred model work."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
import torch
import yaml
from queue_dataset_bridge import freeze_source
from weekly_followup_queue import atomic_write_json, verify_job
from r1111_common import sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from quant_mvp.hierarchy_data import arrays
from quant_mvp.hierarchy import HierarchicalRanker


def main():
    batch = ROOT/'outputs/dataset_v2/data_trials_v1'
    standard = ROOT/'outputs/dataset_v2/standard_v1'
    if (batch/'catalog.json').exists():
        raise FileExistsError('batch already registered')
    for folder in ('registry', 'configs', 'queue/inbox', 'logs'):
        (batch/folder).mkdir(parents=True, exist_ok=True)
    val, history = [standard/'snapshots'/x for x in ('validation', 'history')]
    prior = json.loads((standard/'catalog.json').read_text())['members']
    records = [r for r in prior if r['arm'] in ('B0', 'CS', 'ADN') and r['seed'] == 42 and r['budget'] == 8]
    assert len(records) == 3
    b0 = next(r for r in records if r['arm'] == 'B0')
    base = yaml.safe_load((Path(b0['run'])/'config.yaml').read_text())
    dates = pd.DatetimeIndex(pd.read_parquet(val/'sessions.parquet').date)
    cfg = dict(base, cache_path=str(val/'weekly.parquet'), labels_path=str(val/'labels.parquet'),
               market_path=str(val/'market_features.csv'), universe_path=str(val/'universe.csv'),
               snapshot_manifest=str(val/'manifest.json'), n_days=len(dates), valid_end=len(dates),
               selection_at='2021-01-08T00:00:00+08:00', outer_start='2021-01-08T00:00:00+08:00',
               outer_end='2026-11-03T00:00:00+08:00', evidence_scope='Q1 price-volume exploratory')
    # Reuse requires actual training tensors, not just matching names or split prose.
    original, current = arrays(base), arrays(cfg)
    for i in (0, 1, 2, 3, 4, 5):
        np.testing.assert_array_equal(original[i][:base['train_end']], current[i][:base['train_end']])
    assert original[7] == current[7]
    np.testing.assert_array_equal(original[8], current[8])
    parameters = {}
    for mode in ('zero', 'observed'):
        candidate_cfg = dict(cfg, n_features=33, price_volume_quality=mode)
        candidate = arrays(candidate_cfg)
        np.testing.assert_array_equal(candidate[0][..., :30], current[0])
        for i in (1, 2, 3, 4, 5):
            np.testing.assert_array_equal(candidate[i], current[i])
        if mode == 'zero':
            assert not candidate[0][..., 30:].any()
        frozen = arrays(dict(candidate_cfg, frozen_preprocessing=candidate[9]))
        np.testing.assert_array_equal(frozen[0], candidate[0])
        torch.manual_seed(42)
        model = HierarchicalRanker(candidate_cfg, candidate[8])
        parameters[mode] = sum(p.numel() for p in model.parameters())
        if mode == 'zero':
            zero_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            for k, v in model.state_dict().items():
                torch.testing.assert_close(v, zero_state[k], rtol=0, atol=0)
    assert parameters['zero'] == parameters['observed']
    audit = batch/'registry/price_volume_gate.json'
    atomic_write_json(audit, dict(pass_=True, scope='Q1 price-volume only', parameters=parameters,
        training_prefix_equal=True, masks_labels_base_features_equal=True,
        quality_initial_states_equal=True, frozen_preprocessing_equal=True,
        **{'pass': True}, strict_global_gates_overridden=False))
    source, digest, files = freeze_source(batch)
    for name in ('score_dataset_standard.py', 'evaluate_dataset_three_year.py',
                 'ensemble_best_window.py', 'eval_dataset_experiments.py', 'eval_weekly_architecture.py'):
        dest = source/'scripts'/name
        shutil.copyfile(ROOT/'scripts'/name, dest)
        files[str(dest)] = sha256(dest)
    for snapshot in (val, history):
        manifest = json.loads((snapshot/'manifest.json').read_text())
        for name, expected in manifest['files'].items():
            assert sha256(snapshot/name) == expected
            files[str(snapshot/name)] = expected
        files[str(snapshot/'manifest.json')] = sha256(snapshot/'manifest.json')
    tape = ROOT/'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'
    eligibility = ROOT/'outputs/dataset_v2/replay_inputs_full/eligibility.parquet'
    val_eligibility = standard/'validation_eligibility.parquet'
    for path in (audit, tape, eligibility, val_eligibility,
                 ROOT/'docs/research_20261113_data_trials_protocol.md', Path(__file__).resolve()):
        files[str(path)] = sha256(path)
    for r in records:
        for key in ('validation_scores', 'lock', 'test_scores'):
            files[r[key]] = sha256(r[key])
        for path in (Path(r['run'])/'config.yaml', Path(r['run'])/'preprocessing.json'):
            files[str(path)] = sha256(path)
    (batch/'base_dev.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    jobs = []
    for order, (arm, change) in enumerate((('D4', dict(time_half_life_years=5.)),
                  ('D3_ZERO', dict(price_volume_quality='zero', n_features=33)),
                  ('D3', dict(price_volume_quality='observed', n_features=33)))):
        name = f'{arm}_s42_a1'
        config, run = batch/'configs'/f'{name}.yaml', batch/'runs'/name
        config.write_text(yaml.safe_dump(dict(cfg, **change, source_sha256=digest), sort_keys=False), encoding='utf-8')
        files[str(config)] = sha256(config)
        scores, selection = batch/'scores'/name, batch/'selections'/name
        commands = [
            [sys.executable, '-u', 'scripts/run_weekly_architecture.py', 'train', '--root', str(batch),
             '--dev-data', str(val), '--device', 'cuda', '--cfg', str(config), '--run', str(run)],
            [sys.executable, '-u', 'scripts/score_dataset_standard.py', 'validation', '--run', str(run),
             '--reuse-audit', str(audit), '--snapshot', str(val), '--out', str(scores/'validation.parquet')],
            [sys.executable, '-u', 'scripts/evaluate_dataset_three_year.py', 'select', '--run', str(run),
             '--scores', str(scores/'validation.parquet'), '--snapshot', str(val), '--tape', str(tape),
             '--eligibility', str(val_eligibility), '--out', str(selection)],
            [sys.executable, '-u', 'scripts/score_dataset_standard.py', 'test', '--run', str(run),
             '--reuse-audit', str(audit), '--snapshot', str(history), '--lock', str(selection/'lock.json'),
             '--out', str(scores/'test.parquet')]]
        records.append(dict(id=name, arm=arm, seed=42, budget=8, run=str(run),
            validation_scores=str(scores/'validation.parquet'), lock=str(selection/'lock.json'),
            test_scores=str(scores/'test.parquet'), reused_checkpoint=False))
        jobs.append(dict(id=name, priority=10+order, cwd=str(source), commands=commands,
            outputs=[f'scores/{name}/test.parquet', f'selections/{name}/lock.json',
                     f'runs/{name}/training_state.pt']))
    atomic_write_json(batch/'catalog.json', dict(members=records))
    files[str(batch/'catalog.json')] = sha256(batch/'catalog.json')
    jobs.append(dict(id='report', priority=100, cwd=str(source), needs_states=[j['id'] for j in jobs],
        commands=[[sys.executable, '-u', 'scripts/evaluate_dataset_three_year.py', 'evaluate',
                   '--snapshot', str(history), '--validation-snapshot', str(val), '--tape', str(tape),
                   '--eligibility', str(eligibility), '--catalog', str(batch/'catalog.json'),
                   '--out', str(batch/'report')]], outputs=['report/report.md', 'report/metrics.csv', 'report/paired.csv']))
    atomic_write_json(batch/'registry/pipeline_inputs.json', dict(files=files,
        gates={'registry/price_volume_gate.json': {'scope': 'Q1 price-volume only'}}, python=sys.version))
    for job in jobs:
        job['hash_manifest'] = 'registry/pipeline_inputs.json'
        verify_job(batch, job)
        atomic_write_json(batch/'queue/inbox'/f'{job["id"]}.json', job)
    (batch/'queue/closed').touch()
    print('Registered D4, D3_ZERO, D3; reused B0/CS/ADN; final paired report', flush=True)


if __name__ == '__main__':
    main()
