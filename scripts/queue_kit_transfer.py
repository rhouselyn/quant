"""Register the three matched KiT input arms in the existing GPU worker."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import yaml

from build_dataset_snapshot import sha256
from kit_transfer_data import B0, COLUMNS, ROOT, STANDARD
from queue_dataset_bridge import freeze_source
from weekly_followup_queue import atomic_write_json, verify_job


def register_archive(batch):
    pipeline = json.loads((batch/'registry/pipeline_inputs.json').read_text(encoding='utf-8'))
    source = batch/'source'/pipeline['source_sha256'][:16]
    path = source/'scripts/report_kit_transfer.py'
    shutil.copyfile(ROOT/'scripts'/path.name, path)
    manifest = 'registry/archive_inputs.json'
    risk = batch/'risk_b0_candidates_v2/risk_pairs.csv'
    files = pipeline['files'] | {str(p):sha256(p) for p in (path, risk)}
    atomic_write_json(batch/manifest, dict(pipeline, files=files))
    job = dict(id='archive', cwd=str(source), priority=110, needs_states=['report'], hash_manifest=manifest,
               commands=[[sys.executable,'-u',str(path),str(batch)]],
               outputs=['input_diagnostics.csv','../../docs/research_20261116_kit_transfer_results.md'])
    verify_job(batch, job)
    atomic_write_json(batch/'queue/inbox/archive.json', job)


def register(batch):
    if (batch/'catalog.json').exists():
        raise FileExistsError('KiT batch already registered')
    dataset = STANDARD.parent
    train = dataset/'snapshots/BQ_F0_r2'
    val, history = (STANDARD/'snapshots'/x for x in ('validation', 'history'))
    tape = dataset/'replay_inputs_full/raw_open.parquet'
    eligibility = dataset/'replay_inputs_full/eligibility.parquet'
    val_eligibility = STANDARD/'validation_eligibility.parquet'
    record = next(r for r in json.loads((STANDARD/'catalog.json').read_text(encoding='utf-8'))['members'] if r['arm']=='B0')
    base_path = Path(record['run'])/'config.yaml'
    base = yaml.safe_load(base_path.read_text(encoding='utf-8'))
    assert base['train_end'] == 939 and base['epochs'] == 8 and base['seed'] == 42
    source, source_hash, files = freeze_source(batch)
    for name in ('score_dataset_standard.py', 'evaluate_dataset_three_year.py',
                 'ensemble_best_window.py', 'eval_dataset_experiments.py', 'eval_weekly_architecture.py',
                 'weekly_followup_queue.py', 'kit_transfer_preflight.py'):
        path = source/'scripts'/name
        shutil.copyfile(ROOT/'scripts'/name, path)
        files[str(path)] = sha256(path)
    for snapshot in (train, val, history):
        metadata = snapshot/'manifest.json'
        files[str(metadata)] = sha256(metadata)
        files.update({str(snapshot/name): h for name, h in json.loads(metadata.read_text(encoding='utf-8'))['files'].items()})
    fixed = [base_path, tape, eligibility, val_eligibility, ROOT/'docs/research_20261116_kit_transfer_protocol.md',
             batch/'feature_manifest.json', batch/'features_inputs.json', batch/'risk_b0_candidates_v2/risk_pairs.csv',
             Path(record['lock']), Path(record['run'])/'preprocessing.json']
    for path in (B0/'validation.parquet', B0/'test.parquet'):
        fixed.extend([path, path.with_suffix('.json')])
    lock = json.loads(Path(record['lock']).read_text(encoding='utf-8'))
    files.update({str(Path(record['run'])/f'epoch_{e}.pt'): h for e,h in lock['checkpoint_sha256'].items()})
    files.update({str(p): sha256(p) for p in fixed})
    (batch/'configs').mkdir(exist_ok=True)
    (batch/'queue/inbox').mkdir(parents=True, exist_ok=True)
    (batch/'base_dev.yaml').write_text(yaml.safe_dump(base, sort_keys=False), encoding='utf-8')
    features = json.loads((batch/'feature_manifest.json').read_text(encoding='utf-8'))['files']
    feature_hashes = {Path(p).name: h for p, h in features.items()}
    configs, jobs, records = [], [], [record]
    command = [sys.executable, '-u']
    for arm, feature in [('KITWEEK','weekly'), ('KITDAILY','daily'), ('KITCANDLE','candle')]:
        name = f'research_{arm}_F0_s42_a1'
        run, cfg_path = batch/'runs'/name, batch/'configs'/f'{name}.yaml'
        panel = batch/f'{feature}.parquet'
        files[str(panel)] = feature_hashes[panel.name]
        cfg = dict(base, daily_path=str(panel), daily_weekly_blocks=True, daily_feature_names=COLUMNS,
                   daily_n_days=8, daily_gate_init=0., daily_layers=1, daily_d_model=32,
                   source_sha256=source_hash)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        files[str(cfg_path)] = sha256(cfg_path)
        configs.append(str(cfg_path))
        validation = batch/'scores'/name/'validation.parquet'
        test = validation.with_name('test.parquet')
        selection = batch/'selections'/name
        identity = dict(id=name, arm=arm, seed=42, budget=8, run=str(run), validation_scores=str(validation),
                        lock=str(selection/'lock.json'), test_scores=str(test), reused_checkpoint=False)
        records.append(identity)
        jobs.append(dict(id=name, priority=len(jobs)+10, needs_states=['preflight'], commands=[
            [*command,'scripts/run_weekly_architecture.py','train','--root',str(batch),'--dev-data',str(train),
             '--device','cuda','--cfg',str(cfg_path),'--run',str(run)],
            [*command,'scripts/score_dataset_standard.py','validation','--run',str(run),'--snapshot',str(val),'--out',str(validation)],
            [*command,'scripts/evaluate_dataset_three_year.py','select','--run',str(run),'--scores',str(validation),
             '--snapshot',str(val),'--tape',str(tape),'--eligibility',str(val_eligibility),'--out',str(selection)],
        ], outputs=[str(validation),str(selection/'lock.json'),str(run/'epoch_8.pt')]))
        jobs.append(dict(id=f'test_{name}', priority=30+len(jobs), needs_states=[name], commands=[
            [*command,'scripts/score_dataset_standard.py','test','--run',str(run),'--snapshot',str(history),
             '--lock',str(selection/'lock.json'),'--out',str(test)],
        ], outputs=[str(test)]))
    jobs.append(dict(id='preflight', priority=0, commands=[
        [*command,'scripts/kit_transfer_preflight.py',str(base_path),str(batch/'preflight.json'),*configs],
    ], outputs=['preflight.json']))
    catalog = batch/'catalog.json'
    atomic_write_json(catalog, dict(members=records))
    files[str(catalog)] = sha256(catalog)
    jobs.append(dict(id='report', priority=100, needs_states=[f'test_{r["id"]}' for r in records[1:]], commands=[
        [*command,'scripts/evaluate_dataset_three_year.py','evaluate','--snapshot',str(history),
         '--validation-snapshot',str(val),'--tape',str(tape),'--eligibility',str(eligibility),
         '--catalog',str(catalog),'--out',str(batch/'report')],
    ], outputs=['report/metrics.csv','report/paired.csv','report/report.md']))
    manifest = 'registry/pipeline_inputs.json'
    (batch/'registry').mkdir(exist_ok=True)
    atomic_write_json(batch/manifest, dict(files=files, source_sha256=source_hash, python=sys.version,
                      versions={p: importlib.metadata.version(p) for p in ('torch','numpy','pandas','pyarrow')}))
    for job in jobs:
        job.update(cwd=str(source), hash_manifest=manifest)
        verify_job(batch, job)
        atomic_write_json(batch/'queue/inbox'/f'{job["id"]}.json', job)
    register_archive(batch)
    (batch/'queue/closed').touch()
    print(source/'scripts/weekly_followup_queue.py')


if __name__ == '__main__':
    batch = ROOT/'outputs/kit_transfer_v1'
    if sys.argv[1:] == ['--archive-only']:
        register_archive(batch)
    else:
        register(batch)
