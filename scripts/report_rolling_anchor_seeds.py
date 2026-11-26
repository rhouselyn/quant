"""Aggregate paired rolling-OOF seed experiments from completed weekly ledgers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from replay_tail_rerank import yearly_stats, paired
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility

OUT = ROOT / 'outputs/rolling_anchor_seeds_v1'
SEEDS = (42, 43, 44, 45, 46)
ARMS = tuple(parent + '_' + mode for parent in ('B0', 'PAIR_REPLACE')
             for mode in ('direct', 'e8_direct', 'full', 'swiss6'))
KEYS = ['phase', 'book', 'arm', 'trade_bps', 'borrow_annual']
CORE = ('cagr', 'max_drawdown', 'sharpe', 'mean_turnover')
COHORTS = {'all5': SEEDS, 'new4': SEEDS[1:]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def independently_calculated(frame):
    r = frame.net.to_numpy(float)
    levels = np.r_[1., np.cumprod(1 + r)]
    elapsed = (pd.to_datetime(frame.exit_at, utc=True).max()
               - pd.to_datetime(frame.entry_at, utc=True).min()).total_seconds() / 86400
    std = r.std(ddof=1)
    return dict(cumulative=levels[-1] - 1,
                max_drawdown=np.max(1 - levels / np.maximum.accumulate(levels)),
                sharpe=r.mean() / std * np.sqrt(52) if std > 1e-12 else 0.,
                mean_turnover=frame.turnover.mean(),
                cagr=np.expm1(np.log1p(r).sum() * 365.2425 / elapsed))


def checked_stats(frame):
    frame = frame.sort_values('date')
    assert frame.date.is_unique and np.isfinite(frame.net).all() and frame.net.gt(-1).all()
    result = yearly_stats(frame)
    for field, expected in independently_calculated(frame).items():
        np.testing.assert_allclose(result[field], expected, atol=1e-12, rtol=1e-10, err_msg=field)
    return result


def aggregate_stats(metrics, keys, fields):
    rows = []
    for cohort, seeds in COHORTS.items():
        for key, frame in metrics.loc[metrics.seed.isin(seeds)].groupby(keys, sort=True):
            assert len(frame) == len(seeds) and set(frame.seed) == set(seeds)
            row = dict(zip(keys, key))
            row.update(cohort=cohort, seed_count=len(seeds))
            for field in fields:
                values = frame[field]
                assert values.notna().all()
                row.update({field + '_mean': values.mean(), field + '_std': values.std(ddof=1),
                            field + '_median': values.median(), field + '_min': values.min(),
                            field + '_max': values.max()})
            rows.append(row)
    return pd.DataFrame(rows)


def comparisons():
    pairs = [('PAIR_REPLACE_' + mode, 'B0_' + mode)
             for mode in ('direct', 'e8_direct', 'full', 'swiss6')]
    for parent in ('B0', 'PAIR_REPLACE'):
        pairs += [(parent + '_' + mode, parent + '_' + control)
                  for mode in ('full', 'swiss6') for control in ('direct', 'e8_direct')]
        pairs.append((parent + '_swiss6', parent + '_full'))
    assert len(pairs) == len(set(pairs)) == 14
    return pairs


def pair_tables(weekly, metrics):
    rows, summaries = [], []
    base_keys = ['phase', 'book', 'trade_bps', 'borrow_annual']
    metric_index = metrics.set_index(['seed', *base_keys, 'arm'])
    for key, group in weekly.groupby(base_keys, sort=True):
        case = dict(zip(base_keys, key))
        series = group.pivot(index='date', columns=['seed', 'arm'], values='net').sort_index()
        assert series.notna().all().all()
        for arm, control in comparisons():
            deltas = []
            for seed in SEEDS:
                a, b = (metric_index.loc[(seed, *key, name)] for name in (arm, control))
                delta = dict(seed=seed, cagr_delta=a.cagr - b.cagr,
                             sharpe_delta=a.sharpe - b.sharpe,
                             mdd_improvement=b.max_drawdown - a.max_drawdown,
                             turnover_reduction=b.mean_turnover - a.mean_turnover)
                rows.append(dict(**case, arm=arm, control=control, cohort='single', **delta,
                                 **paired(series[seed, arm].to_numpy(), series[seed, control].to_numpy())))
                deltas.append(delta)
            frame = pd.DataFrame(deltas)
            for cohort, seeds in COHORTS.items():
                selected = frame.loc[frame.seed.isin(seeds)]
                row = dict(**case, arm=arm, control=control, cohort=cohort, seed_count=len(seeds))
                for field in ('cagr_delta', 'sharpe_delta', 'mdd_improvement', 'turnover_reduction'):
                    values = selected[field]
                    row.update({field + '_mean': values.mean(), field + '_std': values.std(ddof=1),
                                field + '_median': values.median(), field + '_min': values.min(),
                                field + '_max': values.max(), field + '_positive_count': int(values.gt(0).sum()),
                                field + '_tie_count': int(values.eq(0).sum())})
                candidate = np.mean([series[seed, arm].to_numpy() for seed in seeds], axis=0)
                baseline = np.mean([series[seed, control].to_numpy() for seed in seeds], axis=0)
                block = paired(candidate, baseline)
                rows.append(dict(**case, arm=arm, control=control, cohort=cohort, seed=-1, **block))
                row.update(block)
                summaries.append(row)
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def display(frame, annual=False):
    columns = ['seed'] + (['year'] if annual else []) + ['arm', 'cumulative' if annual else 'cagr',
                                                               'max_drawdown', 'sharpe', 'mean_turnover']
    frame = frame[columns].copy()
    for field in ('cagr', 'cumulative', 'max_drawdown', 'mean_turnover'):
        if field in frame:
            frame[field] = frame[field].map(lambda x: f'{x * 100:.2f}%')
    frame.sharpe = frame.sharpe.map(lambda x: f'{x:.3f}')
    return frame.to_markdown(index=False)


def stability_display(frame):
    rows = []
    for row in frame.itertuples():
        values = [row.cohort, row.arm]
        for field in CORE:
            scale = 1 if field == 'sharpe' else 100
            values += [f'{getattr(row, field + "_mean") * scale:.3f} ± '
                       f'{getattr(row, field + "_std") * scale:.3f}',
                       f'[{getattr(row, field + "_min") * scale:.3f}, '
                       f'{getattr(row, field + "_max") * scale:.3f}]']
        rows.append(values)
    return pd.DataFrame(rows, columns=['cohort', 'arm', 'CAGR均值±样本std', 'CAGR范围',
                                      'MDD均值±样本std', 'MDD范围', 'Sharpe均值±样本std',
                                      'Sharpe范围', '换手均值±样本std', '换手范围']).to_markdown(index=False)


def publish(out=OUT):
    out = Path(out)
    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    paths = [out / f'seed{seed}/report/weekly.parquet' for seed in SEEDS]
    markers = [path.with_name('complete.json') for path in paths]
    for marker in markers:
        assert marker.exists(), f'Incomplete seed: {marker}'
        assert json.loads(marker.read_text()).get('status', 'complete') == 'complete'
    frames = []
    for seed, path in zip(SEEDS, paths):
        frame = pd.read_parquet(path)
        assert frame.seed.eq(seed).all()
        assert set(frame.arm) == set(ARMS)
        assert len(frame) == 21600
        frames.append(frame)
    weekly = pd.concat(frames, ignore_index=True)
    weekly['date'] = pd.to_datetime(weekly.date)
    assert not weekly.duplicated(['seed', *KEYS, 'date']).any()
    assert len(weekly) == 108000
    np.testing.assert_allclose(weekly.net, weekly.gross_ret - weekly.trading_cost - weekly.borrow_cost,
                               rtol=0, atol=1e-12)
    assert set(weekly.book) == {'L20', 'S10', 'LS50'}
    assert set(weekly.phase) == {'validation', 'test'}
    assert set(weekly.trade_bps) == {10, 30}
    np.testing.assert_allclose(weekly.borrow_annual, weekly.trade_bps.map({10: .0835, 30: .12}), atol=0, rtol=0)
    metrics, years = [], []
    schedules = {}
    for key, frame in weekly.groupby(['seed', *KEYS], sort=True):
        frame = frame.sort_values('date')
        case = dict(zip(['seed', *KEYS], key))
        assert len(frame) == {'validation': 153, 'test': 297}[case['phase']]
        dates = frame.date.to_numpy()
        if case['phase'] not in schedules:
            schedules[case['phase']] = dates
        np.testing.assert_array_equal(dates, schedules[case['phase']])
        metrics.append(dict(**case, **checked_stats(frame)))
        for year, part in frame.groupby(frame.date.dt.year):
            years.append(dict(**case, year=int(year), partial_year=year == 2026, **checked_stats(part)))
    metrics, years = pd.DataFrame(metrics), pd.DataFrame(years)
    stability = aggregate_stats(metrics, KEYS, CORE)
    annual_stability = aggregate_stats(years, [*KEYS, 'year'], ('cumulative', *CORE))
    paired_table, paired_stability = pair_tables(weekly, metrics)
    weekly.to_parquet(report / 'weekly.parquet', index=False)
    for name, frame in [('metrics', metrics), ('yearly', years), ('stability', stability),
                        ('yearly_stability', annual_stability), ('paired', paired_table),
                        ('paired_stability', paired_stability)]:
        frame.to_csv(report / f'{name}.csv', index=False)
    focus = 'phase == "test" and book == "LS50" and trade_bps == 10'
    main = metrics.query(focus).sort_values(['seed', 'arm'])
    stable = stability.query(focus).sort_values(['cohort', 'arm'])
    paired_focus = paired_stability.query(focus).sort_values(['cohort', 'arm', 'control'])
    core_hashes = {str(path): sha(path) for path in [*paths, *markers, Path(__file__),
                  report / 'metrics.csv', report / 'yearly.csv', report / 'stability.csv',
                  report / 'paired_stability.csv', report / 'weekly.parquet']}
    rows = []
    comparison = paired_focus.query('arm == "PAIR_REPLACE_swiss6" and control == "B0_swiss6"')
    for row in comparison.itertuples():
        rows.append(f'{row.cohort}：替换pair瑞士相对B0瑞士，CAGR较高{row.cagr_delta_positive_count}/{row.seed_count}个seed、'
                    f'Sharpe较高{row.sharpe_delta_positive_count}/{row.seed_count}个seed、'
                    f'MDD较低{row.mdd_improvement_positive_count}/{row.seed_count}个seed；'
                    f'平均CAGR差{row.cagr_delta_mean*100:.2f}个百分点，平均Sharpe差{row.sharpe_delta_mean:.3f}；'
                    f'种子平均周序列净均值差{row.mean_delta_bps:.3f}bp，8周块95%区间'
                    f'[{row.mean_lo_bps:.3f}, {row.mean_hi_bps:.3f}]bp。')
    text = [
        '# B0与替换softIC主干接滚动样本外精排：五seed结果',
        '日期：2026-11-18 Asia/Shanghai。状态：complete（五seed周账本齐全，指标独立重算验收通过）。'
        '协议：[五seed登记](research_20261118_rolling_anchor_seeds_protocol.md)。'
        '父批：[seed42发现结果](research_20261118_rolling_anchor_rerank_results.md)。',
        '## 结论与跨seed稳定性', *rows,
        'all5包含42–46，new4仅43–46。seed42参与了发现阶段，须优先结合new4判断复现性。'
        '不同seed共享同一市场路径，样本std描述训练随机性，不能当作五份独立市场证据；'
        '没有按历史选最佳seed或构造事后seed集成。数值高低本身不构成风险调整优越性或显著性判决。',
        '## 数据、训练、表示及费用口径',
        'B0保留原损失；PAIR_REPLACE关闭0.5 softIC、改为0.5随机pair。每seed有对应的2010/2014/2018截止主干，'
        '均按原预算8轮；2010前缀产生2010–2013向量，2014前缀产生2014–2017向量，'
        '410输入周、408成熟元训练周。最终完整2018主干固定第8轮产生精排验证/历史表示。'
        '主干与前缀、裁判训练使用对应seed，不跨seed借用向量；seed42复用已验收结果。',
        '128个固定2008–2009输入锚点沿父批seed42名单，各折用自己的冻结编码器和预处理编码股票与同一锚点，'
        '余弦相似度提供共同语义坐标，不把元训练向量交给未来2018模型重新编码。'
        '这一处理消除共同正交旋转/维度置换影响，不能消除跨模型相似结构漂移。',
        '每seed每父多空独立反对称裁判，128→32 GELU、拼接64→16 GELU→1，全部有效pair幅度加权logistic，'
        '日期等权、AdamW lr .001/wd .01、12轮；全比较路径验证净Sharpe选单轮，平局取早，'
        '全比较与六轮瑞士共享同一选定裁判。Swiss首轮配对seed固定42，后续近分且优先未交手，'
        '稀疏图聚合规则沿父批。固定首配与锚点不随训练seed变化，以减少无关随机性。',
        '2018–2020完整验证153周，历史2021-01-08起297周，最后决策2026-10-23、退出2026-11-02；'
        '历史已在父批读过，本次为探索性历史复检。direct沿各seed完整验证多空独立选单轮后邻近三轮融合；'
        'e8_direct为生成精排表示的同第8轮编码器原头。选轮系统对照与同checkpoint诊断分别保留。',
        '组合L20/S10各自全资本，LS50为Top20多头/Bottom10空头各50%名义预算；'
        '全可用多池，空池按原历史资格及成交额前40%，LS50排除最终多头。'
        '主档10bp交易加8.35%年借券，压力30bp加12%；候选、成熟、执行和缺失估值规则不变。'
        'CAGR按实际entry到exit日历，年度收益为当年累计净收益，MDD包含初始净值1，'
        'Sharpe按周sqrt(52)，换手为连续权重绝对变化之和的周均；2026为非全年。',
        '## 全期LS50：10bp', display(main),
        '## 跨seedLS50稳定性：10bp',
        '收益、MDD、换手均值/std/范围单位为%；Sharpe无量纲。样本std使用ddof=1；'
        '均值/中位数/最小/最大完整机器表见stability.csv，年度稳定性见yearly_stability.csv。',
        stability_display(stable),
        '## 同seed配对稳定性：10bp',
        'CAGR差为候选减对照，MDD改善为对照减候选，换手减少为对照减候选；正数均表示该指标较好。'
        '下表收益与回撤差为百分点，换手差为百分比名义资本。正增量个数不含平局。',
    ]
    view = paired_focus[['cohort','arm','control','seed_count','cagr_delta_mean','cagr_delta_positive_count',
                         'sharpe_delta_mean','sharpe_delta_positive_count','mdd_improvement_mean',
                         'mdd_improvement_positive_count','turnover_reduction_mean',
                         'turnover_reduction_positive_count','mean_delta_bps','mean_lo_bps','mean_hi_bps']].copy()
    for col in ('cagr_delta_mean','mdd_improvement_mean','turnover_reduction_mean'):
        view[col] *= 100
    text.append(view.to_markdown(index=False, floatfmt='.3f'))
    text += ['置信区间复用既有paired函数：5000次8周移动块重抽样；跨seed区间基于先按日期平均各seed周收益后的'
             '候选/对照序列，整块共同重抽，保留seed共享市场路径。此序列用于比较均值，不是可执行集成组合净值。'
             '逐seed区间、最差10%周差及跨seed中位数/范围在paired.csv与paired_stability.csv；'
             '这些区间没有做多重比较校正。',
             '## 压力费用LS50：30bp交易、12%年借券',
             display(metrics.query('phase == "test" and book == "LS50" and trade_bps == 30').sort_values(['seed','arm'])),
             stability_display(stability.query('phase == "test" and book == "LS50" and trade_bps == 30').sort_values(['cohort','arm'])),
             '## 逐年LS50四指标：10bp',
             '每年独立从连续周账本截取，年度MDD从该年初始净值1起算；年度换手保留实际年界连续持仓变化。']
    for seed in SEEDS:
        text += [f'### seed{seed}', display(years.query(f'{focus} and seed == @seed').sort_values(['year','arm']), annual=True)]
    text += ['## 验收与证据',
             '聚合要求五seed均有完成标志，合计108000行；各seed/方法/费用的153验证、297历史日历逐项一致，'
             '不存在重复周，费用分解net=gross-trading-borrow通过。所有全期和年度累计收益、CAGR、'
             'MDD、Sharpe、换手由周账本重新计算，并用独立公式交叉校验；不使用旧指标表拼接。'
             '模型/向量/预处理/锚点/选择锁身份及运行退出码由执行批次manifest和各seed验收记录提供；'
             '本汇总不把完成标志当成这些模型边界审计的替代。',
             f'复现：`python scripts/report_rolling_anchor_seeds.py --out {out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else str(out)}`；'
             '`--self-check`仅运行合成账本与跨seed聚合检查。产物：report/weekly.parquet、metrics.csv、yearly.csv、'
             'stability.csv、yearly_stability.csv、paired.csv、paired_stability.csv、complete.json。'
             'CSV包含L20/S10/LS50、验证/历史、双费用全量；本正文保留主要LS50核心表。',
             '### 核心SHA256',
             *[f'- `{path}`：`{digest}`' for path, digest in core_hashes.items()],
             '## 限制与后续',
             '已读历史、seed42发现与多方案比较限制仍在；五seed只衡量优化/采样随机性，不能修复市场期选择偏差。'
             '固定幸存池、回溯行业/复权、缺失估值/受阻成交代理、历史借券资格不等于实际券源等原限制继承。'
             '未验证新未读市场期或真实成交，未部署、未自动扩超参或seed。仅本机、未异地归档。'
             '继续研究须另行登记，不能按本次历史挑seed或把历史最优组合当确认性结果。']
    doc = ROOT / 'docs/research_20261118_rolling_anchor_seeds_results.md'
    doc.write_text('\n\n'.join(text) + '\n', encoding='utf-8')
    write_json(report / 'complete.json', dict(status='complete', seeds=list(SEEDS), weekly_rows=len(weekly),
               metrics_rows=len(metrics), yearly_rows=len(years), source_sha256=sha(Path(__file__)),
               independent_metrics_audit='pass', evidence_sha256=core_hashes, results_sha256=sha(doc)))
    print('complete: five seeds, 108000 weekly rows, independent metrics and paired stability passed', flush=True)
    return metrics, years, stability, paired_stability


def self_check():
    dates = pd.date_range('2021-01-01', periods=24, freq='W-FRI')
    returns = np.resize(np.array([.02, -.03, .01, .005]), len(dates))
    frame = pd.DataFrame(dict(date=dates, net=returns, turnover=np.linspace(.5, 1, len(dates)),
                              entry_at=dates + pd.Timedelta(days=3), exit_at=dates + pd.Timedelta(days=10)))
    result = checked_stats(frame)
    assert result['max_drawdown'] > 0 and result['mean_turnover'] == .75
    summary = pd.DataFrame([dict(seed=seed, kind='x', cagr=float(seed)) for seed in SEEDS])
    stable = aggregate_stats(summary, ['kind'], ['cagr']).set_index('cohort')
    np.testing.assert_allclose(stable.loc['all5', 'cagr_mean'], 44.)
    np.testing.assert_allclose(stable.loc['new4', 'cagr_mean'], 44.5)
    np.testing.assert_allclose(stable.loc['all5', 'cagr_std'], np.std(SEEDS, ddof=1))
    assert len(comparisons()) == 14
    ledgers, values = [], []
    for seed in SEEDS:
        for index, arm in enumerate(ARMS):
            case = dict(seed=seed, phase='validation', book='LS50', arm=arm,
                        trade_bps=10, borrow_annual=.0835)
            ledger = frame.assign(net=frame.net + (seed - 42) * .0001 + index * .00001, **case)
            ledgers.append(ledger)
            values.append(dict(**case, **checked_stats(ledger)))
    pairs, stable_pairs = pair_tables(pd.concat(ledgers), pd.DataFrame(values))
    assert len(pairs) == 14 * 7 and len(stable_pairs) == 14 * 2
    same = stable_pairs.query('arm == "PAIR_REPLACE_swiss6" and control == "B0_swiss6" and cohort == "all5"').iloc[0]
    assert same.cagr_delta_positive_count == 5
    np.testing.assert_allclose(same.mean_delta_bps, .4, atol=1e-10)
    print('self-check passed: independent metrics, all5/new4 statistics, paired seed matching and common-week blocks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        publish(args.out)
