"""Independently check completed bridge artifacts and publish the paired results."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import run_pretrained_old_bce128 as batch

ROOT, OUT = batch.ROOT, batch.OUT
RESULT = ROOT / 'docs/research_20261201_pretrained_old_bce128_results.md'
STATUS = ROOT / 'docs/research_20261201_pretrained_old_bce128_status.md'
EVIDENCE = ROOT / 'docs/evidence/20261201_pretrained_old_bce128'


def preflight_books():
    """Use already-published old signals, never a new candidate's test output."""
    _, frame, schedule = batch.frozen.evaluation_frame('test')
    days = pd.DatetimeIndex(batch.read(batch.PARENT / 'dates.json')['test'])
    np.testing.assert_array_equal(schedule.date, days)
    signals = pd.read_csv(batch.PARENT / 'signals.csv', parse_dates=['date']).set_index('date')[['old_plain', 'old_fixed5']].reindex(days)
    data, dates, *_ = batch.legacy_inputs()
    scores = pd.concat([pd.DataFrame(dict(date=day, symbol=data['symbols'], score_long=data['score'][dates.get_loc(day)])) for day in days])
    source = frame.merge(scores, on=['date', 'symbol'], validate='one_to_one')
    source['score_short'] = source.score_long
    _, weekly = batch.ENGINE(source, schedule, signals)
    ref = pd.read_parquet(batch.PARENT / 'weekly.parquet')
    found = weekly.query('rule=="full"').merge(ref.query('rule=="full" and arm in ["old_plain","old_fixed5"]'),
        on=['arm', 'fee', 'date'], validate='one_to_one')
    assert len(found) == 1180
    for key in ('net', 'gross_ret', 'turnover', 'trading_cost', 'borrow_cost'):
        np.testing.assert_allclose(found[key+'_x'], found[key+'_y'], atol=1e-12, rtol=0)
    books = batch.frozen.baskets(batch.frozen.cases()['P6_MUON_SQRELU_linear'], schedule)
    registered = pd.read_csv(batch.frozen.SIGNAL, parse_dates=['date']).set_index('date').fixed_5.reindex(days)
    difference = pd.DataFrame(dict(date=days, old708=signals.old_fixed5.to_numpy(), registered634=registered.to_numpy()))
    difference['changed_direction'] = (difference.old708 > 0) != (difference.registered634 > 0)
    difference.to_csv(OUT / 'baseline_signal_difference.csv', index=False)
    assert difference.changed_direction.sum() == 1
    def picker(rows, ln, sn, lw, sw):
        day = rows.date.iloc[0]
        return {(s, name): weight/n for s, n, names, weight in
                ((1, 20, books['L20'][day][0], lw), (-1, 10, books['S10'][day][1], sw)) if weight > 0 for name in names}
    ref = pd.read_parquet(batch.frozen.OUT / 'weekly.parquet').query('arm=="P6_MUON_SQRELU_linear" and mode=="frozen_bce"')
    stats = []
    for fee, borrow in ((10, .0835), (30, .12)):
        w, events = batch.replay(frame, days, (20, 10, .5, .5), fee, borrow,
            long_share_by_date=dict(zip(days, registered.gt(0).astype(float))), target_picker=picker)
        w = batch.append_leg_returns(w, events, fee)
        other = ref.loc[ref.trade_bps.eq(fee)].sort_values('date')
        np.testing.assert_array_equal(w.date, other.date)
        for key in ('net', 'gross_ret', 'turnover', 'trading_cost', 'borrow_cost'):
            np.testing.assert_allclose(w[key], other[key], atol=1e-12, rtol=0)
        stats.append(dict(trade_bps=fee, **independent_stats(w.merge(schedule, on='date', validate='one_to_one'))))
    batch.write(OUT / 'book_preflight.json', dict(status='passed', only_previously_published_signals=True,
        old_weekly_rows=1180, current_baseline_weekly_rows=590, current_baseline=stats,
        old708_vs_registered634_changed_direction=1, leg_attribution_checked=True))
    print('Old and current baseline: 1770 frozen reference weeks reproduced', flush=True)


def independent_stats(frame):
    frame = frame.sort_values('date')
    r = frame.net.to_numpy(float)
    wealth = np.r_[1., np.cumprod(1+r)]
    days = (pd.to_datetime(frame.exit_at, utc=True).max()-pd.to_datetime(frame.entry_at, utc=True).min()).total_seconds()/86400
    return dict(cagr=float(np.expm1(np.log1p(r).sum()*365.2425/days)),
        cumulative=float(wealth[-1]-1), max_drawdown=float(np.max(1-wealth/np.maximum.accumulate(wealth))),
        sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(52)), mean_turnover=float(frame.turnover.mean()))


def audit():
    batch.verify_inputs()
    complete = batch.read(OUT / 'complete.json')
    assert complete['status'] == 'complete' and complete['heads'] == 24 and complete['updates'] == 2400
    for path, digest in complete['files'].items():
        assert batch.sha(path) == digest
    lock = batch.read(OUT / 'validation_lock.json')
    assert len(lock['selections']) == 24 and len(lock['heads']) == 24
    dates = batch.read(batch.PARENT / 'dates.json')
    r = batch.rosters()
    for phase in ('train', 'validation', 'test'):
        assert r.loc[r.phase.eq(phase), 'date'].astype(str).tolist() == dates[phase]
    trace = pd.read_csv(OUT / 'training_loss.csv')
    assert len(trace) == 2400 and not trace.duplicated(['arm', 'seed', 'step']).any()
    control_trace = pd.read_csv(batch.PARENT / 'training_loss.csv')
    old_error = []
    for row in lock['selections']:
        assert batch.sha(row['path']) == lock['heads'][row['path']] == row['sha256']
        curve = trace.loc[trace.arm.eq(row['arm']) & trace.seed.eq(row['seed'])].sort_values('step')
        np.testing.assert_array_equal(curve.step, np.arange(1, 101))
        best = curve.loc[curve.val_bce.idxmin()]
        assert best.step == row['step'] and abs(best.val_bce-row['val_bce']) < 1e-12
        assert row['frozen_after10']
        if row['family'] == 'old':
            cp = torch.load(row['path'], weights_only=True, map_location='cpu')
            ref = torch.load(batch.PARENT / f"{row['arm']}_s{row['seed']}.pt", weights_only=True, map_location='cpu')
            error = max(float((value-ref['state'][key]).abs().max()) for key, value in cp['state'].items())
            assert error < 2e-6
            old_error.append(error)
            other = control_trace.loc[control_trace.arm.eq(row['arm']) & control_trace.head_seed.eq(row['seed'])].sort_values('step')
            np.testing.assert_allclose(curve[['train_bce', 'val_bce']], other[['train_bce', 'val_bce']], atol=2e-6, rtol=0)
    assert len(old_error) == 6
    indices = np.load(OUT / 'prior_index.npy')
    keys = pd.read_csv(OUT / 'window_keys.csv', parse_dates=['date'])
    assert len(keys) == 48971 and int((indices >= 0).sum()) == 19235
    embedded = 0
    for family, dimension in [('kronos', 512), ('chronos', 4608)]:
        folder = OUT / 'embeddings' / family
        meta = batch.read(folder / 'complete.json')
        assert batch.sha(folder / 'vectors.npy') == meta['vectors_sha256']
        vectors = np.load(folder / 'vectors.npy', mmap_mode='r')
        prior = np.load(batch.PRIOR / 'embeddings' / family / 'vectors.npy', mmap_mode='r')
        assert vectors.shape == (48971, dimension)
        for start in range(0, len(keys), 256):
            end = min(start+256, len(keys))
            pos = np.flatnonzero(indices[start:end] >= 0)+start
            np.testing.assert_array_equal(vectors[pos], prior[indices[pos]])
            assert np.isfinite(vectors[start:end]).all()
        positions = np.flatnonzero(indices < 0)
        for start in range(0, len(positions), 256):
            path = folder / f'chunk_{start:06d}.npz'
            assert batch.sha(path) == batch.read(path.with_suffix('.json'))['sha256']
            with np.load(path) as a:
                np.testing.assert_array_equal(vectors[positions[start:start+len(a['vectors'])]], a['vectors'])
                embedded += len(a['vectors'])
    member = pd.read_csv(OUT / 'member_logits.csv', parse_dates=['date'])
    signal = pd.read_csv(OUT / 'signals.csv', parse_dates=['date'])
    assert len(member) == 21384 and len(signal) == 7128
    aggregated = member.groupby(['arm', 'phase', 'date']).logit.mean().rename('expected').reset_index()
    merged = signal.merge(aggregated, on=['arm', 'phase', 'date'], validate='one_to_one')
    np.testing.assert_allclose(merged.logit, merged.expected, atol=2e-7, rtol=1e-6)
    quality = pd.read_csv(OUT / 'quality.csv')
    with np.load(batch.PARENT / 'old_s42_data.npz') as a:
        label = dict(train=a['y'], validation=a['vy'], test=np.load(OUT / 'history_gap.npy'))
    for row in quality.itertuples():
        source = signal if row.seed == -1 else member.loc[member.seed.eq(row.seed)]
        source = source.loc[source.arm.eq(row.arm) & source.phase.eq(row.phase)].sort_values('date')
        z, y = source.logit.to_numpy(), label[row.phase] > 0
        expected_bce = np.mean(np.maximum(z, 0)+np.log1p(np.exp(-np.abs(z)))-z*y)
        np.testing.assert_allclose(row.bce, expected_bce, atol=1e-12, rtol=0)
        np.testing.assert_allclose(row.accuracy, ((z > 0) == y).mean(), atol=1e-12, rtol=0)
    weekly = pd.read_parquet(OUT / 'weekly.parquet')
    assert len(weekly) == 10030 and not weekly.duplicated(['book', 'arm', 'trade_bps', 'date']).any()
    np.testing.assert_allclose(weekly.net, weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost, atol=1e-12, rtol=0)
    np.testing.assert_allclose(weekly.net, weekly.long_net+weekly.short_net, atol=1e-12, rtol=0)
    metrics = pd.read_csv(OUT / 'metrics.csv')
    assert len(metrics) == 102
    for row in metrics.itertuples():
        part = weekly.loc[weekly.book.eq(row.book) & weekly.arm.eq(row.arm) & weekly.trade_bps.eq(row.trade_bps)]
        np.testing.assert_array_equal(part.sort_values('date').date.astype(str), dates['test'])
        if row.period == 'through2025':
            part = part.loc[part.date.dt.year < 2026]
        elif row.period == 'post202406':
            part = part.loc[part.date >= '2024-07-01']
        for key, value in independent_stats(part).items():
            np.testing.assert_allclose(getattr(row, key), value, atol=1e-12, rtol=1e-10)
    # Recheck both reference books using only frozen weekly artifacts.
    references = [('old20_10', pd.read_parquet(batch.PARENT / 'weekly.parquet').query('rule=="full"').rename(columns={'fee':'trade_bps'})),
                  ('current_baseline', pd.read_parquet(batch.frozen.OUT / 'weekly.parquet').query('arm=="P6_MUON_SQRELU_linear" and mode=="frozen_bce"').assign(arm='registered_baseline'))]
    reproduced = 0
    for book, ref in references:
        arms = ['old_plain', 'old_fixed5'] if book == 'old20_10' else ['registered_baseline']
        found = weekly.loc[weekly.book.eq(book) & weekly.arm.isin(arms)].merge(ref.loc[ref.arm.isin(arms)], on=['arm', 'trade_bps', 'date'], validate='one_to_one')
        assert len(found) == 590*len(arms)
        for key in ('net', 'gross_ret', 'turnover', 'trading_cost', 'borrow_cost'):
            np.testing.assert_allclose(found[key+'_x'], found[key+'_y'], atol=1e-12, rtol=0)
        reproduced += len(found)
    result = dict(status='passed', heads=24, training_updates=2400, old_heads=6, old_max_parameter_error=max(old_error),
        stock_weeks=48971, reused_per_encoder=19235, encoded_total=embedded, weekly_rows=10030, independently_checked_metrics=102,
        reference_weekly_rows_reproduced=reproduced, input_manifest=batch.sha(OUT / 'input_manifest.json'),
        validation_lock=batch.sha(OUT / 'validation_lock.json'), completed_at=pd.Timestamp.now(tz='Asia/Shanghai').isoformat())
    batch.write(OUT / 'independent_audit.json', result)
    return metrics, result


def publish(metrics, audit_result):
    quality = pd.read_csv(OUT / 'quality.csv')
    full = metrics.query('period=="full"').copy()
    display = full[['book', 'arm', 'trade_bps', 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']].copy()
    for key in ('cagr', 'max_drawdown', 'mean_turnover'):
        display[key] *= 100
    choices = pd.DataFrame(batch.read(OUT / 'validation_lock.json')['selections'])
    text = ['# 旧473周BCE的Kronos/Chronos可学习128维投影对照',
        f"2026-12-01 Asia/Shanghai；complete，验收时间{audit_result['completed_at']}。"
        '[冻结协议](research_20261201_pretrained_old_bce128_protocol.md)。',
        '## 方法与边界',
        '原40/10名单、标签、708固定变体及473/123/295周全部保留。外部股票表示各自按训练期标准化，'
        '只加可学习Linear(D,128)后接未修改的LegPool；无PCA/新池化/市场通道。新增adapter和原proj共同训练10步后冻结，'
        'Adam0.001、wd0.01、100步，按123周验证BCE每头独立选步，三原始logit均值阈值0。'
        'old为三个真实旧编码器，外部每种一个冻结编码器，三seed仅头初始化。CPU与CUDA设备差异已登记。',
        '同一旧任务信号分别指导旧选股20/10和当前P6+线性baseline的L20/S10。它不重训当前选股主干，不改变名单。'
        '两费档10/30bp及年借券8.35/12%，资本为满仓全多或全空。',
        '本批继承旧任务父批708统一记零增强，不是登记baseline早期634完整收益增强。'
        '两个已公布旧信号在295周中相差1周；原634冻结头以registered_baseline另列，'
        '同样473基础训练日期并不使两组增强权重相同。见[参考桥接附录](research_20261201_pretrained_old_bce128_baseline_bridge.md)。',
        '## 同期结果', 'CAGR、MDD及平均周换手单位%；Sharpe按周收益样本标准差×sqrt(52)。',
        display.to_markdown(index=False, floatfmt='.4f'),
        '## 概率质量', quality.query('seed==-1').to_markdown(index=False, floatfmt='.6f'),
        '## 验证选择', choices[['family', 'arm', 'seed', 'step', 'val_bce', 'dimension', 'device']].to_markdown(index=False, floatfmt='.6f'),
        '## 配对与集中度',
        '完整同增强old/old_adapter配对8周块5000次区间见证据paired.csv；删最强1/3/5个增量周见cuts.csv，'
        '逐年见yearly.csv，截至2025及2024-07后分期见metrics.csv。分期/多seed不恢复历史测试独立性。',
        '## 验收与判决边界',
        f"24头2400步、102指标和10030周账独立检查通过；旧六头最大参数误差{audit_result['old_max_parameter_error']:.3g}，"
        '旧book两增强及当前baseline固定5%共1770条周账复现。48,971股票周各两套表示，19,235复用、29,736补编码；'
        '复用和新增缓存逐行与原缓存/分块相等。训练标签、权重、选步和集成概率另行核对。',
        '全部验证和测试已经被多次研究读取；Kronos预训练截至2024-06，Chronos语料时间界限不明。'
        '价量决策窗口因果不代表预训练无污染。本批没有以新接法重做外部随机/打乱负对照，前批负对照不能代替本批控制。'
        '历史收益即使较高也只构成探索性线索，尚不支持自动升级baseline。继承幸存池、回溯复权/行业、'
        '原股票向量及名单样本内和融券/开盘代理限制；不是可成交或未来收益承诺。',
        '## 复现与证据',
        f"输入清单SHA `{audit_result['input_manifest']}`；验证锁SHA `{audit_result['validation_lock']}`。"
        '[可随仓库分发的轻量证据](evidence/20261201_pretrained_old_bce128/README.md)。'
        '完整原始权重/股票窗口/embedding仅本机outputs/pretrained_old_bce128_v1及前批模型目录，未核异地备份。'
        '运行命令 `outputs\\pretrained_longshort_v1\\venv\\Scripts\\python.exe -u scripts\\run_pretrained_old_bce128.py run`；'
        '验收报告命令同解释器执行 `scripts\\report_pretrained_old_bce128.py`。']
    RESULT.write_text('\n\n'.join(text)+'\n', encoding='utf8')
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    names = ['input_manifest.json', 'rule_lock.json', 'task_audit.json', 'windows.json', 'validation_lock.json',
             'training_loss.csv', 'signals.csv', 'member_logits.csv', 'quality.csv', 'metrics.csv', 'yearly.csv',
             'paired.csv', 'cuts.csv', 'weekly.parquet', 'independent_audit.json', 'complete.json', 'report_manifest.json', 'tests.json', 'book_preflight.json', 'baseline_signal_difference.csv']
    for name in names:
        shutil.copy2(OUT / name, EVIDENCE / name)
    batch.write(EVIDENCE / 'manifest.json', dict(files={name: batch.sha(EVIDENCE / name) for name in names}))
    (EVIDENCE / 'README.md').write_text('# 旧BCE外部表示128维投影证据\n\n'
        '协议及结果见上级docs。manifest.json给出本目录每个机器产物的SHA；训练/验证锁和周账用于复算，'
        '窗口、embedding和大模型权重仍仅本机，未核异地备份。24头2400步、10030周账，独立检查见independent_audit.json。\n', encoding='utf8')
    brief = '旧473周BCE外部表示128维投影（2026-12-01完成）：[协议](research_20261201_pretrained_old_bce128_protocol.md) · [双book对照与验收](research_20261201_pretrained_old_bce128_results.md)。24头2400步、10030周账及旧六头参数/曲线复现通过；原634冻结baseline另列；历史已读及外部预训练重叠限制仍在，未自动替换baseline。'
    STATUS.write_text('# 本批运行状态\n\n'+brief+'\n\n主训练、双book历史测试及独立验收均已完成；本批无在训任务。\n', encoding='utf8')
    p = ROOT / 'docs/INDEX.md'
    lines = p.read_text(encoding='utf8').splitlines()
    lines = [brief if line.startswith('旧473周BCE接外部embedding可学习128维投影') else line for line in lines]
    p.write_text('\n'.join(lines)+'\n', encoding='utf8')
    p = ROOT / 'docs/experiment_ledger.md'
    p.write_text(p.read_text(encoding='utf8')+'\n\n2026-12-01｜pretrained-old-bce128-v1｜complete：'+brief+'\n', encoding='utf8')
    p = ROOT / 'docs/experiment_tree.json'
    tree = json.loads(p.read_text(encoding='utf8'))
    node = next(n for n in tree['nodes'] if n['id'] == 'pretrained-old-bce128')
    node['status'], node['status_as_of'] = 'complete', audit_result['completed_at']
    node['notes']['状态'] = '24头2400步与10030周账完成；旧六头参数/曲线及两类book参考复现，原634冻结baseline另列；非独立历史复检，未改baseline。'
    for kind, path in [('report', str(RESULT.relative_to(ROOT)).replace('\\', '/')),
                       ('manifest', 'docs/evidence/20261201_pretrained_old_bce128/manifest.json')]:
        if not any(s['path'] == path for s in node['sources']):
            node['sources'].append(dict(kind=kind, path=path))
    p.write_text(json.dumps(tree, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    for command in ([], ['--check']):
        subprocess.run([sys.executable, str(ROOT / 'scripts/render_experiment_tree.py'), *command], cwd=ROOT, check=True)
    batch.write(OUT / 'report_complete.json', dict(status='complete', result=str(RESULT), result_sha256=batch.sha(RESULT),
        audit=batch.sha(OUT / 'independent_audit.json'), evidence_manifest=batch.sha(EVIDENCE / 'manifest.json')))
    print(display.to_string(index=False), flush=True)


def main(wait):
    batch.immutable(OUT / 'report_manifest.json', dict(files={str(p.resolve()): batch.sha(p) for p in
        [Path(__file__), OUT / 'tests.json', ROOT / 'tests/test_projected_leg_pool.py', ROOT / 'tests/test_pretrained_old_bce128_pipeline.py']},
        purpose='No training changes; post-completion independent audit and publication', input_manifest=batch.sha(OUT / 'input_manifest.json')))
    last = None
    while wait and not (OUT / 'complete.json').exists():
        current = batch.read(OUT / 'state.json')
        if current['status'] == 'failed':
            raise RuntimeError('Training failed: see supervisor.err.log and state.json')
        if current['status'] != last:
            print('Waiting for batch:', current, flush=True)
            last = current['status']
        time.sleep(15)
    metrics, checked = audit()
    publish(metrics, checked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    try:
        torch.set_num_threads(4)
        with threadpool_limits(limits=4):
            if args.preflight:
                preflight_books()
            else:
                main(args.wait)
    except Exception:
        batch.write(OUT / 'report_failed.json', dict(status='failed', traceback=traceback.format_exc()))
        raise
