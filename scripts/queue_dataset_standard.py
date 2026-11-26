"""Replace pending F0 work with the restored three-year validation pipeline."""
import json
from pathlib import Path
import shutil
import sys
import yaml
import pandas as pd

from queue_dataset_bridge import freeze_source
from weekly_followup_queue import atomic_write_json, verify_job
from r1111_common import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = ROOT/'outputs/dataset_v2/exploratory_F0'
    batch = ROOT/'outputs/dataset_v2/standard_v1'
    val, history = [batch/'snapshots'/x for x in ('validation','history')]
    audit = batch/'reuse_audit.json'
    if json.loads(audit.read_text()).get('pass') is not True:
        raise ValueError('reuse audit must pass')
    if (batch/'catalog.json').exists():
        raise FileExistsError('standard batch already registered')
    source, source_hash, files = freeze_source(batch)
    for name in ('score_dataset_standard.py', 'evaluate_dataset_three_year.py',
                 'ensemble_best_window.py', 'eval_dataset_experiments.py', 'eval_weekly_architecture.py'):
        dest = source/'scripts'/name
        shutil.copyfile(ROOT/'scripts'/name, dest)
        files[str(dest)] = sha256(dest)
    for snapshot in (val, history):
        manifest = json.loads((snapshot/'manifest.json').read_text())
        files.update({str(snapshot/name): digest for name,digest in manifest['files'].items()})
        files[str(snapshot/'manifest.json')] = sha256(snapshot/'manifest.json')
    tape = ROOT/'outputs/dataset_v2/replay_inputs_full/raw_open.parquet'
    eligibility = ROOT/'outputs/dataset_v2/replay_inputs_full/eligibility.parquet'
    val_eligibility = batch/'validation_eligibility.parquet'
    files.update({str(p):sha256(p) for p in (audit,tape,eligibility,val_eligibility)})
    for folder in ('registry','queue/inbox','configs'):
        (batch/folder).mkdir(parents=True,exist_ok=True)
    shutil.copyfile(old/'base_dev.yaml', batch/'base_dev.yaml')
    records, jobs = [], []
    candidates = []
    for path in sorted((old/'queue/inbox').glob('research*.json')):
        job = json.loads(path.read_text())
        state = old/'queue/state'/f'{job["id"]}.json'
        if state.exists() and json.loads(state.read_text())['state'] == 'done':
            candidates.append((job, True))
    pending = old/'queue/superseded_F0_1932'
    for path in sorted(pending.glob('*.json')):
        job = json.loads(path.read_text())
        if not job['id'].startswith('report'):
            candidates.append((job, False))
    dates = pd.DatetimeIndex(pd.read_parquet(val/'sessions.parquet').date)
    manifest_path = val/'manifest.json'
    for index,(prior, reuse) in enumerate(candidates):
        name = prior['id']
        oldcfg = old/'configs'/f'{name}.yaml'
        cfg = yaml.safe_load(oldcfg.read_text())
        budget, seed = cfg['epochs'], cfg['seed']
        arm = name.split('_F0_')[0].removeprefix('research_').removeprefix('budget12_')
        run = (old if reuse else batch)/'runs'/name
        commands = []
        if reuse:
            for asset in [run/'config.yaml',run/'preprocessing.json',
                          *[run/f'epoch_{e}.pt' for e in range(1,budget+1)]]:
                files[str(asset)] = sha256(asset)
        if not reuse:
            cfg.update(cache_path=str(val/'weekly.parquet'), labels_path=str(val/'labels.parquet'),
                       universe_path=str(val/'universe.csv'), market_path=str(val/'market_features.csv'),
                       snapshot_manifest=str(manifest_path), n_days=len(dates), valid_end=len(dates),
                       selection_at='2021-01-08T00:00:00+08:00', outer_start='2021-01-08T00:00:00+08:00',
                       outer_end='2026-11-03T00:00:00+08:00', source_sha256=source_hash)
            config = batch/'configs'/f'{name}.yaml'
            config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            files[str(config)] = sha256(config)
            commands.append([sys.executable,'-u','scripts/run_weekly_architecture.py','train',
                             '--root',str(batch),'--dev-data',str(val),'--device','cuda',
                             '--cfg',str(config),'--run',str(run)])
        score_dir = batch/'scores'/name
        selection_dir = batch/'selections'/name
        long_args = ['--run',str(run),'--reuse-audit',str(audit)]
        commands += [
            [sys.executable,'-u','scripts/score_dataset_standard.py','validation',*long_args,
             '--snapshot',str(val),'--out',str(score_dir/'validation.parquet')],
            [sys.executable,'-u','scripts/evaluate_dataset_three_year.py','select',
             '--run',str(run),'--scores',str(score_dir/'validation.parquet'),
             '--snapshot',str(val),'--tape',str(tape),'--eligibility',str(val_eligibility),
             '--out',str(selection_dir)],
            [sys.executable,'-u','scripts/score_dataset_standard.py','test',*long_args,
             '--snapshot',str(history),'--lock',str(selection_dir/'lock.json'),
             '--out',str(score_dir/'test.parquet')],
        ]
        record = dict(id=name, arm=arm, seed=seed, budget=budget, run=str(run),
                      validation_scores=str(score_dir/'validation.parquet'),
                      lock=str(selection_dir/'lock.json'),test_scores=str(score_dir/'test.parquet'),
                      reused_checkpoint=reuse)
        records.append(record)
        jobs.append(dict(id=name,cwd=str(source),priority=(10+index if reuse else 100+index),
                         commands=commands,outputs=[f'scores/{name}/test.parquet',f'selections/{name}/lock.json']))
    atomic_write_json(batch/'catalog.json',dict(members=records))
    files[str(batch/'catalog.json')] = sha256(batch/'catalog.json')
    base = dict(files=files)
    atomic_write_json(batch/'registry/pipeline_inputs.json',base)
    # Preserve a fast report for existing models before longer replication jobs.
    for label, subset, priority in (
        ('initial', [r for r in records if r['reused_checkpoint']],90),
        ('complete', records,200)):
        catalog = batch/'registry'/f'{label}_catalog.json'
        atomic_write_json(catalog,dict(members=subset))
        files[str(catalog)] = sha256(catalog)
        jobs.append(dict(id=f'report_{label}',cwd=str(source),priority=priority,
                         needs_states=[r['id'] for r in subset],
                         commands=[[sys.executable,'-u','scripts/evaluate_dataset_three_year.py','evaluate',
                                    '--snapshot',str(history),'--validation-snapshot',str(val),'--tape',str(tape),
                                    '--eligibility',str(eligibility),
                                    '--catalog',str(catalog),'--out',str(batch/f'report_{label}')]],
                         outputs=[f'report_{label}/report.md',f'report_{label}/metrics.csv',f'report_{label}/paired.csv']))
    atomic_write_json(batch/'registry/pipeline_inputs.json',base)
    for job in jobs:
        job['hash_manifest']='registry/pipeline_inputs.json'
        verify_job(batch,job)
        atomic_write_json(batch/'queue/inbox'/f'{job["id"]}.json',job)
    (batch/'queue/closed').touch()
    print(f'{len(records)} model pipelines queued, {sum(r["reused_checkpoint"] for r in records)} reused, two reports')


if __name__ == '__main__':
    main()
