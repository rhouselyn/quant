"""Replicate the frozen KiT input experiment with paired seeds 43 and 44."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import yaml

from r1111_common import ROOT, sha256
from weekly_followup_queue import atomic_write_json, verify_job


REPORT = 'research_20261116_kit_seed_results.md'
PEERS = ('KITDAILY', 'KITWEEK', 'B0')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def register(batch):
    if (batch/'registry/pipeline_inputs.json').exists():
        raise FileExistsError(batch/'registry/pipeline_inputs.json')
    parent = batch.with_name('kit_transfer_v1')
    source_manifest = read(parent/'registry/pipeline_inputs.json')
    key = source_manifest['source_sha256'][:16]
    original = parent/'source'/key
    source = batch/'source'/key
    files = source_manifest['files'].copy()
    original_score = original/'scripts/score_dataset_standard.py'
    patched_score = ROOT/'scripts'/original_score.name
    old_line = "    elif cfg.get('daily_weekly_blocks'):"
    new_line = "    elif cfg.get('daily_weekly_blocks') or (args.reuse_audit is None and (args.run/'config.initial.yaml').is_file()):"
    assert original_score.read_text(encoding='utf-8').replace(old_line, new_line) == patched_score.read_text(encoding='utf-8')
    for name, digest in tuple(files.items()):
        path = Path(name)
        if path.is_relative_to(original):
            copy = source/path.relative_to(original)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(patched_score if path == original_score else path, copy)
            files[str(copy)] = sha256(copy) if path == original_score else digest
    archiver = source/'scripts'/Path(__file__).name
    shutil.copyfile(__file__, archiver)
    protocol = ROOT/'docs/research_20261116_kit_seed_protocol.md'
    files.update({str(p):sha256(p) for p in (archiver,protocol)})

    members = read(parent/'catalog.json')['members']
    assert {(r['arm'],r['seed']) for r in members} == {(arm,42) for arm in ('KITCANDLE',*PEERS)}
    for r in members:
        run = Path(r['run'])
        lock = read(Path(r['lock']))
        files.update({str(run/f'epoch_{e}.pt'):h for e,h in lock['checkpoint_sha256'].items()})
        paths = [run/'config.yaml',run/'preprocessing.json',Path(r['lock'])]
        for field in ('validation_scores','test_scores'):
            path = Path(r[field])
            assert sha256(path) == read(path.with_suffix('.json'))['scores_sha256']
            paths.extend([path,path.with_suffix('.json')])
        files.update({str(p):sha256(p) for p in paths})

    (batch/'configs').mkdir(exist_ok=True)
    (batch/'registry').mkdir(exist_ok=True)
    (batch/'queue/inbox').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(parent/'base_dev.yaml',batch/'base_dev.yaml')
    files[str(batch/'base_dev.yaml')] = sha256(batch/'base_dev.yaml')
    jobs, history = [], []
    records = [dict(r,reused_checkpoint=True) for r in members]
    for seed in (43,44):
        for r in members:
            old = r['id'] if r['arm'] != 'B0' else 'research_KITWEEK_F0_s42_a1'
            name = r['id'].replace('_s42_',f'_s{seed}_')
            cfg = yaml.safe_load((Path(r['run'])/'config.yaml').read_text(encoding='utf-8'))
            cfg.update(seed=seed,source_sha256=source_manifest['source_sha256'])
            cp = batch/'configs'/f'{name}.yaml'
            cp.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            files[str(cp)] = sha256(cp)

            def relocate(value):
                return value.replace(str(parent),str(batch)).replace(old,name)

            for prefix, collection, priority in (('',jobs,10+len(jobs)),('test_',history,30+len(history))):
                template = read(parent/'queue/inbox'/f'{prefix}{old}.json')
                commands = [[relocate(x) for x in c if x != '--resume'] for c in template['commands']]
                collection.append(dict(id=f'{prefix}{name}',priority=priority,commands=commands,
                                       outputs=[relocate(x) for x in template['outputs']]))
            score = batch/'scores'/name
            records.append(dict(r,id=name,seed=seed,reused_checkpoint=False,run=str(batch/'runs'/name),
                                validation_scores=str(score/'validation.parquet'),test_scores=str(score/'test.parquet'),
                                lock=str(batch/'selections'/name/'lock.json')))
    assert len(jobs)==len(history)==8 and len(records)==12
    for job in history:
        job['needs_states'] = [j['id'] for j in jobs]
    catalog = batch/'catalog.json'
    atomic_write_json(catalog,dict(members=records))
    files[str(catalog)] = sha256(catalog)
    combined = read(parent/'queue/inbox/report.json')
    combined['commands'] = [[x.replace(str(parent),str(batch)) for x in c] for c in combined['commands']]
    combined['needs_states'] = [j['id'] for j in history]
    archive = dict(id='archive',priority=110,needs_states=['report'],
                   commands=[[sys.executable,'-u',str(archiver),'report',str(batch)]],
                   outputs=['seed_pairs.csv',f'../../docs/{REPORT}'])
    manifest = 'registry/pipeline_inputs.json'
    atomic_write_json(batch/manifest,dict(source_manifest,files=files))
    for job in [*jobs,*history,combined,archive]:
        job.update(cwd=str(source),hash_manifest=manifest)
        atomic_write_json(batch/'queue/inbox'/f'{job["id"]}.json',job)
    verify_job(batch,jobs[0])
    (batch/'queue/closed').touch()
    print(source/'scripts/weekly_followup_queue.py')


def report(batch):
    result = batch/'report'
    catalog = batch/'catalog.json'
    summary = read(result/'summary.json')
    assert summary['catalog_sha256'] == sha256(catalog)
    names = {r['id']:(r['arm'],str(r['seed'])) for r in read(catalog)['members']}
    names.update({f'{arm}_e8_ensemble':(arm,'融合') for arm in ('KITCANDLE',*PEERS)})
    raw = pd.read_csv(result/'paired.csv').query('book == "L20" and control_book == "L20" and missing_penalty == 0')
    raw[['arm','seed']] = pd.DataFrame(raw.portfolio.map(names).tolist(),index=raw.index)
    raw['peer'] = raw.control.map(lambda x:names[x][0])
    raw = raw.query('arm == "KITCANDLE" and peer in @PEERS')
    main = raw.query('trade_bps == 10 and borrow_annual == .0835').copy()
    keys = ['phase','peer','seed']
    stress = raw.query('trade_bps == 30 and borrow_annual == .12')
    main = main.merge(stress[keys+['mean_delta_bps']],on=keys,validate='one_to_one',suffixes=('','_stress'))
    assert len(main)==24 and set(main.seed)=={'42','43','44','融合'}
    assert main.groupby('phase').weeks.unique().map(list).to_dict()=={'test':[297],'validation':[153]}
    main.to_csv(batch/'seed_pairs.csv',index=False)
    lines = ['# KiT 日线表示的配对种子复核结果','',
             '按[预登记协议](research_20261116_kit_seed_protocol.md)完成 42/43/44 配对，新增种子为 43/44。主项为验证 L20 同周净差。','']
    verdicts = []
    for peer in PEERS:
        rows = main.query('phase == "validation" and peer == @peer and seed != "42"')
        fused = rows[rows.seed.eq('融合')].iloc[0]
        positive = (rows[['mean_delta_bps','mean_delta_bps_stress']] > 0).all().all()
        verdict = ('方向复现，融合区间支持正增量' if fused.delta_L8_lo_bps > 0 else '方向复现，融合区间仍跨零') if positive else '未通过预登记的方向复现标准'
        verdicts.append(f'KITCANDLE − {peer}：{verdict}。')
    lines.extend([*verdicts,'','| 阶段 | 蜡烛相对 | 种子 | 净差 bp/周 | 8 周块 95% 区间 | 30bp 压力净差 |',
                  '| --- | --- | --- | ---: | ---: | ---: |'])
    for r in main.sort_values(['phase','peer','seed'],ascending=[False,True,True]).itertuples():
        phase = '验证' if r.phase=='validation' else '已读历史'
        lines.append(f'| {phase} | {r.peer} | {r.seed} | {r.mean_delta_bps:+.2f} | '
                     f'[{r.delta_L8_lo_bps:+.2f}, {r.delta_L8_hi_bps:+.2f}] | {r.mean_delta_bps_stress:+.2f} |')
    lines += ['', '融合先平均同周股票分数，再重建组合。三种子共享相同市场周，历史属于已读复核。', '',
              '证据见[完整账本与换手费用](../outputs/kit_transfer_seed_v1/report/metrics.csv)、[逐年](../outputs/kit_transfer_seed_v1/report/yearly.csv)、[选轮锁与身份](../outputs/kit_transfer_seed_v1/report/summary.json)和[配对数据](../outputs/kit_transfer_seed_v1/seed_pairs.csv)。','']
    docs = batch.parents[1]/'docs'
    out = docs/REPORT
    temp = out.with_suffix('.tmp')
    temp.write_text('\n'.join(lines),encoding='utf-8')
    temp.replace(out)
    with (docs/'experiment_ledger.md').open('a',encoding='utf-8') as log:
        log.write(f'\n## KiT 配对种子复核\n\n{" ".join(verdicts)} [结果]({REPORT})。\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('register','report'))
    parser.add_argument('batch',type=Path,nargs='?',default=ROOT/'outputs/kit_transfer_seed_v1')
    args = parser.parse_args()
    {'register':register,'report':report}[args.stage](args.batch.resolve())
