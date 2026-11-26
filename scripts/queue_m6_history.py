"""Register and report the two-stage P6 market-history experiment."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from r1111_common import ROOT, sha256
from weekly_followup_queue import atomic_write_json, verify_job


TOPIC = 'research_20261116_m6_history'
SEEDS = (42, 43, 44)
ARMS = (('P6', 'M6SUMMARY', 'M6GRU'), ('M6FROZEN', 'M6ADALN'))
PAIRS = ((('M6SUMMARY', 'P6'), ('M6GRU', 'P6'), ('M6GRU', 'M6SUMMARY')),
         (('M6ADALN', 'M6FROZEN'),))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_id(arm, seed):
    return f'research_{arm}_F0_s{seed}_a1'


def register(batch):
    from queue_dataset_bridge import freeze_source
    from run_weekly_architecture import validate_dev_paths

    if batch.exists():
        raise FileExistsError(batch)
    parent = ROOT/'outputs/p6_tail_v1'
    old_id = run_id('P6TAIL', 42)
    prior = read(parent/'registry/pipeline_inputs.json')
    source, digest, files = freeze_source(batch)
    for p in (ROOT/'scripts').glob('*.py'):
        copy = source/'scripts'/p.name
        shutil.copyfile(p, copy)
        files[str(copy)] = sha256(copy)
    dev = ROOT/'outputs/dataset_v2/snapshots/BQ_F0_r2'
    files.update({p: h for p, h in prior['files'].items() if Path(p).is_relative_to(dev.parents[1])})
    base = next(r for r in read(parent/'catalog.json')['members'] if r['arm'] == 'P6')
    run = Path(base['run'])
    lock_path = Path(base['lock'])
    lock = read(lock_path)
    assert lock['validation_weeks'] == 153
    base_cfg = yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
    for field in ('validation_scores', 'test_scores'):
        p = Path(base[field])
        meta = p.with_suffix('.json')
        assert sha256(p) == read(meta)['scores_sha256']
        files.update({str(p): sha256(p), str(meta): sha256(meta)})
    files.update({str(run/f'epoch_{e}.pt'): h for e, h in lock['checkpoint_sha256'].items()})
    for p in (lock_path, run/'config.yaml', run/'preprocessing.json', run/'distribution.json',
              ROOT/'docs'/f'{TOPIC}_protocol.md'):
        files[str(p)] = sha256(p)
    for directory in ('configs', 'queue/inbox', 'registry'):
        (batch/directory).mkdir(parents=True)
    shutil.copyfile(run/'config.yaml', batch/'base_dev.yaml')
    files[str(batch/'base_dev.yaml')] = sha256(batch/'base_dev.yaml')
    driver = source/'scripts'/Path(__file__).name
    jobs = []

    def add(id, deps, commands, outputs):
        jobs.append(dict(id=id, priority=len(jobs), cwd=str(source), needs_states=deps,
                         commands=commands, outputs=outputs,
                         hash_manifest='registry/pipeline_inputs.json'))

    for stage, arms in enumerate(ARMS, 1):
        report_name = f'report_{stage}'
        gate = f'preflight_{stage}'
        driver_cmd = [sys.executable, '-u', str(driver)]
        add(gate, ['report_1'] if stage == 2 else [],
            [driver_cmd+['preflight', str(batch), str(stage)]], [f'registry/{gate}.json'])
        members, trains, histories = [], [], []
        for arm in arms:
            for seed in SEEDS:
                if (arm, seed) == ('P6', 42):
                    members.append(base)
                    continue
                name = run_id(arm, seed)
                cfg = dict(base_cfg, seed=seed, source_sha256=digest)
                if arm != 'P6':
                    cfg['market_history'] = {'M6SUMMARY':'summary', 'M6GRU':'gru',
                                             'M6FROZEN':'gru', 'M6ADALN':'adaln'}[arm]
                if stage == 2:
                    cfg['market_history_checkpoint'] = str(batch/'runs'/run_id('M6GRU', seed)/'epoch_8.pt')
                validate_dev_paths(cfg, dev)
                config = batch/'configs'/f'{name}.yaml'
                config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
                files[str(config)] = sha256(config)
                for prefix, collection in (('', trains), ('test_', histories)):
                    template = read(parent/'queue/inbox'/f'{prefix}{old_id}.json')
                    def relocate(s):
                        return s.replace(str(parent), str(batch)).replace(old_id, name)
                    collection.append((f'{prefix}{name}',
                                       [[relocate(x) for x in c] for c in template['commands']],
                                       [relocate(x) for x in template['outputs']]))
                score = batch/'scores'/name
                members.append(dict(id=name, arm=arm, seed=seed, budget=8, run=str(batch/'runs'/name),
                                    validation_scores=str(score/'validation.parquet'),
                                    test_scores=str(score/'test.parquet'),
                                    lock=str(batch/'selections'/name/'lock.json')))
        for name, commands, outputs in trains:
            add(name, [gate], commands, outputs)
        for name, commands, outputs in histories:
            add(name, [r[0] for r in trains], commands, outputs)
        catalog = batch/f'catalog_{stage}.json'
        atomic_write_json(catalog, dict(members=members))
        files[str(catalog)] = sha256(catalog)
        evaluate = read(parent/'queue/inbox/report.json')['commands'][0]
        evaluate = [x.replace(str(parent), str(batch)) for x in evaluate]
        evaluate[evaluate.index('--catalog')+1] = str(catalog)
        evaluate[evaluate.index('--out')+1] = str(batch/report_name)
        add(report_name, [r[0] for r in histories],
            [evaluate, driver_cmd+['report', str(batch), str(stage)]],
            [f'{report_name}/m6_pairs.csv', f'../../docs/{TOPIC}_stage{stage}_results.md'])
    for job in jobs:
        path = batch/'queue/inbox'/f'{job["id"]}.json'
        atomic_write_json(path, job)
        files[str(path)] = sha256(path)
    manifest = dict(files=files, python=prior['python'], versions=prior['versions'], source_sha256=digest)
    atomic_write_json(batch/'registry/pipeline_inputs.json', manifest)
    verify_job(batch, jobs[0])
    assert len(jobs) == 32
    (batch/'queue/closed').touch()
    print(driver)


def preflight(batch, stage):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    from quant_mvp.financial_return import build_model, date_mean_nll, training_anchors, within_group_pair_loss
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import make_batch

    torch.set_num_threads(4)
    device = torch.device('cuda')
    arms = ARMS[stage-1][-2:]
    stats = {}
    for arm in arms:
        cfg = yaml.safe_load((batch/'configs'/f'{run_id(arm, 42)}.yaml').read_text(encoding='utf-8'))
        data = arrays(cfg)
        _, y, valid, market, available = data[:5]
        anchors = training_anchors(cfg, valid, available)
        assert len(anchors) == 779 and np.isfinite(market[anchors[:, None]-np.arange(7,-1,-1)]).all()
        dates = anchors[-16:].tolist()
        batch_tensors = make_batch(data, dates, cfg, device)
        np.testing.assert_array_equal(batch_tensors[2].cpu().numpy(),
                                      np.stack([market[t-7:t+1] for t in dates]))
        torch.manual_seed(42)
        model = build_model(cfg, data[8], data[9]).to(device).train()
        torch.cuda.reset_peak_memory_stats()
        out = model(*batch_tensors)
        target = torch.as_tensor(y[dates], device=device)
        mask = torch.as_tensor(valid[dates], device=device) & batch_tensors[3]
        loss = date_mean_nll(out, target, mask, model.family, mean_s_ref=model.s_ref)
        loss = loss + .1 * within_group_pair_loss(out, target, mask, model.s_ref)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.clip_grad_norm_(1.))
        if stage == 2:
            assert all(p.grad is None and not p.requires_grad for p in model.market_gru.parameters())
        stats[arm] = dict(loss=float(loss.detach()), peak_mib=torch.cuda.max_memory_allocated()/2**20)
        del model, out, loss, batch_tensors
    atomic_write_json(batch/'registry'/f'preflight_{stage}.json', {'pass': True, 'arms': stats})


def report(batch, stage):
    from replay_kit_risk import paired

    dest = batch/f'report_{stage}'
    catalog = batch/f'catalog_{stage}.json'
    assert read(dest/'summary.json')['catalog_sha256'] == sha256(catalog)
    names = {(r['arm'], r['seed']):r['id'] for r in read(catalog)['members']}
    weekly = pd.read_parquet(dest/'weekly.parquet').query('book == "L20"')
    rows = []
    for (phase, cost, borrow, penalty), group in weekly.groupby(
        ['phase', 'trade_bps', 'borrow_annual', 'missing_penalty']
    ):
        net = group.pivot(index='date', columns='portfolio', values='net').sort_index()
        assert len(net) == {'validation':153, 'test':297}[phase] and np.isfinite(net).all().all()
        for arm, control in PAIRS[stage-1]:
            for seed in (*SEEDS, 'ensemble'):
                a, b = [f'{k}_e8_ensemble' if seed == 'ensemble' else names[k,seed] for k in (arm, control)]
                rows.append(dict(phase=phase, cost=cost, borrow=borrow, penalty=penalty,
                                 arm=arm, control=control, seed=seed,
                                 **paired(net[a].to_numpy(), net[b].to_numpy())))
    result = pd.DataFrame(rows)
    result.to_csv(dest/'m6_pairs.csv', index=False)
    main = result.query('cost == 10 and borrow == .0835 and penalty == 0')
    stress = result.query('cost == 30 and borrow == .12 and penalty == 0')
    keys = ['phase','arm','control','seed']
    main = main.merge(stress[keys+['mean_delta_bps']], on=keys, validate='one_to_one',
                      suffixes=('', '_stress'))
    assert len(main) == 8 * len(PAIRS[stage-1])
    lines = [f'# M6 市场表示与 AdaLN 第 {stage} 阶段结果', '',
             f'完成[预登记协议]({TOPIC}_protocol.md)第 {stage} 阶段。表中单位为 bp/周，区间为 95% 同周移动块区间。', '']
    verdicts = []
    for (arm, control), g in main.query('phase == "validation"').groupby(['arm','control']):
        individual, fused = g[g.seed.ne('ensemble')], g[g.seed.eq('ensemble')].iloc[0]
        passed = ((individual[['mean_delta_bps','tail10_delta_bps']] > 0).all().all()
                  and min(fused.mean_lo_bps, fused.tail10_lo_bps, fused.mean_delta_bps_stress) > 0)
        verdicts.append(f'{arm} 相对 {control}'+('通过' if passed else '未通过')+'预登记验证门槛。')
    lines.extend([*verdicts, '', '| 阶段 | 比较 | Seed | 净差 [区间] | 尾部差 [区间] | 压力净差 |',
                  '| --- | --- | --- | ---: | ---: | ---: |'])
    for r in main.sort_values(['phase','arm','control'], ascending=[False,True,True]).itertuples():
        phase = '验证' if r.phase == 'validation' else '已读历史'
        lines.append(f'| {phase} | {r.arm} − {r.control} | {r.seed} | '
                     f'{r.mean_delta_bps:+.2f} [{r.mean_lo_bps:+.2f}, {r.mean_hi_bps:+.2f}] | '
                     f'{r.tail10_delta_bps:+.2f} [{r.tail10_lo_bps:+.2f}, {r.tail10_hi_bps:+.2f}] | '
                     f'{r.mean_delta_bps_stress:+.2f} |')
    lines.extend(['', f'证据见[配对数据](../outputs/{batch.name}/{dest.name}/m6_pairs.csv)、'
                  f'[标准指标](../outputs/{batch.name}/{dest.name}/metrics.csv)、'
                  f'[逐年数据](../outputs/{batch.name}/{dest.name}/yearly.csv)。三种子共享市场周。', ''])
    docs = batch.parents[1]/'docs'
    out = docs/f'{TOPIC}_stage{stage}_results.md'
    temp = out.with_suffix('.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(out)
    with (docs/'experiment_ledger.md').open('a', encoding='utf-8') as ledger:
        ledger.write(f'\n## M6 市场表示第 {stage} 阶段\n\n{" ".join(verdicts)} [结果]({out.name})。\n')


def worker(batch):
    lock = batch.parent/'dataset_v2/gpu.lock'
    print(f'Waiting for {lock} at {datetime.now().isoformat()}', flush=True)
    while lock.exists():
        try:
            pid = read(lock)['pid']
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(1)
            continue
        if os.name == 'nt':
            import ctypes
            handle = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)
            if handle:
                alive = ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 258
                ctypes.windll.kernel32.CloseHandle(handle)
            else:
                alive = False
            if not alive and lock.exists() and read(lock)['pid'] == pid:
                raise RuntimeError(f'stale GPU lock for PID {pid}')
        time.sleep(10)
    subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('weekly_followup_queue.py')),
                    '--root', str(batch), '--gpu-lock', str(lock)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('register','preflight','report','worker'))
    parser.add_argument('batch', type=Path, nargs='?', default=ROOT/'outputs/m6_history_v1')
    parser.add_argument('stage', type=int, nargs='?', choices=(1,2))
    args = parser.parse_args()
    if args.action in ('report','preflight'):
        if args.stage is None:
            parser.error('stage is required')
        {'report':report, 'preflight':preflight}[args.action](args.batch.resolve(), args.stage)
    else:
        {'register':register, 'worker':worker}[args.action](args.batch.resolve())
