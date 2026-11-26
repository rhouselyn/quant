"""Register matched seed 43/44 runs when D3 improves validation net CAGR."""
import copy
import json
from pathlib import Path
import sys

import yaml
from r1111_common import sha256
from weekly_followup_queue import atomic_write_json, verify_job


def main(batch):
    registry = batch / 'registry'
    inbox = batch / 'queue/inbox'
    report = json.loads((inbox / 'report.json').read_text())
    source = Path(report['cwd'])
    sys.path.insert(0, str(source / 'scripts'))
    import evaluate_data_trials_report as ev

    base = json.loads((batch / 'catalog.json').read_text())['members']
    records = [r for r in base if r['arm'] in ('D3', 'D3_ZERO')]
    args = report['commands'][0]
    val = Path(args[args.index('--validation-snapshot') + 1])
    tape = Path(args[args.index('--tape') + 1])
    eligibility = batch.parent / 'standard_v1/validation_eligibility.parquet'
    proxy, schedule, digest = ev.phase_proxy(val, ev.snapshot(val), tape, eligibility, phase='validation')
    results, masks = {}, []
    for record in records:
        path = Path(record['validation_scores'])
        lock = json.loads(Path(record['lock']).read_text())
        if (lock['validation_scores_sha256'] != sha256(path)
                or lock['short_information_sets_sha256'] != digest
                or lock['validation_weeks'] != len(schedule)):
            raise ValueError('D3 validation lock differs from replay inputs')
        scores = ev.valid_scores(path, ev.START, ev.TEST_START, list(range(1, 9)))
        frame = ev.score_pair(proxy, *[ev.fuse_epochs(scores, lock[leg + '_epochs'])
                                       for leg in ('long', 'short')], schedule)
        masks.append(frame.score_long.notna())
        results[record['arm']] = {
            book: ev.metrics(ev.run_book(frame, schedule, ev.SCOPES[book], 10, .0835)[0])
            for book in ('L20', 'S10', 'LS50')
        }
    if not masks[0].equals(masks[1]):
        raise ValueError('D3 and zero control validation masks differ')
    improved = [book for book in ('L20', 'S10')
                if results['D3'][book]['cagr'] > results['D3_ZERO'][book]['cagr']]
    atomic_write_json(registry / 'd3_replication_decision.json',
                      dict(phase='validation', weeks=len(schedule), improved_legs=improved,
                           metrics=results, seeds=[42, 43, 44] if improved else [42]))
    if not improved:
        return

    manifest = json.loads((batch / report['hash_manifest']).read_text())
    jobs, expanded = [], records.copy()
    for seed in (43, 44):
        for record in records:
            original = record['id']
            name = original.replace('_s42_', f'_s{seed}_')
            job = json.loads((inbox / f'{original}.json').read_text())
            job.update(id=name, priority=110 + seed)
            job['commands'] = [[arg.replace(original, name) for arg in cmd] for cmd in job['commands']]
            job['outputs'] = [out.replace(original, name) for out in job['outputs']]
            config = batch / 'configs' / f'{name}.yaml'
            cfg = yaml.safe_load((batch / 'configs' / f'{original}.yaml').read_text())
            cfg['seed'] = seed
            config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            manifest['files'][str(config)] = sha256(config)
            expanded.append(dict(record, id=name, seed=seed, **{
                key: record[key].replace(original, name)
                for key in ('run', 'validation_scores', 'test_scores', 'lock')
            }))
            jobs.append(job)

    catalog = registry / 'd3_three_seed_catalog.json'
    atomic_write_json(catalog, dict(members=expanded))
    manifest['files'][str(catalog)] = sha256(catalog)
    final = copy.deepcopy(report)
    final.update(id='report_d3_three_seed', priority=200, needs_states=[j['id'] for j in jobs])
    cmd = final['commands'][0]
    cmd[cmd.index('--catalog') + 1] = str(catalog)
    cmd[cmd.index('--out') + 1] = str(batch / 'report_d3_three_seed')
    final['outputs'] = [out.replace('report/', 'report_d3_three_seed/') for out in final['outputs']]
    new_manifest = 'registry/d3_three_seed_inputs.json'
    atomic_write_json(batch / new_manifest, manifest)
    for job in [*jobs, final]:
        job['hash_manifest'] = new_manifest
        verify_job(batch, job)
        atomic_write_json(inbox / f'{job["id"]}.json', job)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
