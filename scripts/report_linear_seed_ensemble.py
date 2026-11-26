"""Report five matched linear rerankers and their executable rank ensembles."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from report_rolling_anchor_seeds import (ROOT, checked_stats, paired, sha, write_json,
                                        aggregate_stats, stability_display)

OUT = ROOT / 'outputs/linear_seed_ensemble_v1'
SEEDS = (42, 43, 44, 45, 46)
ARMS = ('B0_direct', 'B0_linear')
BASE = ['phase', 'book', 'trade_bps', 'borrow_annual']
KEYS = [*BASE, 'arm', 'seed', 'ensemble']
CORE = ('cagr', 'max_drawdown', 'sharpe', 'mean_turnover')
DELTA = ('cagr_delta', 'sharpe_delta', 'mdd_improvement', 'turnover_reduction')


def validate(frame):
    frame = frame.copy()
    frame.date = pd.to_datetime(frame.date)
    assert set(frame.arm) == set(ARMS)
    assert set(frame.seed) == {-1, *SEEDS}
    assert frame.ensemble.isin([True, False]).all()
    assert frame.ensemble.eq(frame.seed.eq(-1)).all()
    assert set(frame.phase) == {'validation', 'test'}
    assert set(frame.book) == {'L20', 'S10', 'LS50'}
    assert set(frame.trade_bps) == {10, 30}
    assert not frame.duplicated([*KEYS, 'date']).any()
    np.testing.assert_allclose(frame.borrow_annual, frame.trade_bps.map({10: .0835, 30: .12}), rtol=0, atol=0)
    np.testing.assert_allclose(frame.net, frame.gross_ret-frame.trading_cost-frame.borrow_cost, rtol=0, atol=1e-12)
    assert frame.seed.eq(-1).sum() == 5400
    return frame


def calculate(frame):
    metrics, years, schedules = [], [], {}
    for key, ledger in frame.groupby(KEYS, sort=True):
        case = dict(zip(KEYS, key))
        ledger = ledger.sort_values('date')
        assert len(ledger) == {'validation': 153, 'test': 297}[case['phase']]
        if case['phase'] not in schedules:
            schedules[case['phase']] = ledger.date.to_numpy()
        np.testing.assert_array_equal(ledger.date, schedules[case['phase']])
        metrics.append(dict(**case, **checked_stats(ledger)))
        for year, part in ledger.groupby(ledger.date.dt.year):
            years.append(dict(**case, year=int(year), partial_year=year == 2026, **checked_stats(part)))
    return pd.DataFrame(metrics), pd.DataFrame(years)


def pairs_for_case():
    pairs = [('linear_vs_direct', 'B0_linear', seed, 'B0_direct', seed, seed) for seed in SEEDS]
    pairs.append(('ensemble_linear_vs_ensemble_direct', 'B0_linear', -1, 'B0_direct', -1, -1))
    for arm in ARMS:
        pairs += [('ensemble_vs_members', arm, -1, arm, seed, seed) for seed in SEEDS]
    assert len(pairs) == 16
    return pairs


def comparisons(metrics, annual=False):
    keys = [*BASE, 'year'] if annual else BASE
    rows = []
    for key, group in metrics.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        indexed = group.set_index(['arm', 'seed']).sort_index()
        assert len(group) == 12 and indexed.index.is_unique
        for name, aa, sa, bb, sb, member in pairs_for_case():
            a, b = indexed.loc[(aa, sa)], indexed.loc[(bb, sb)]
            row = dict(**case, comparison=name, candidate_arm=aa, candidate_seed=sa,
                       control_arm=bb, control_seed=sb, member_seed=member,
                       cagr_delta=a.cagr-b.cagr, sharpe_delta=a.sharpe-b.sharpe,
                       mdd_improvement=b.max_drawdown-a.max_drawdown,
                       turnover_reduction=b.mean_turnover-a.mean_turnover)
            if annual:
                row['cumulative_delta'] = a.cumulative-b.cumulative
            for field in CORE + (('cumulative',) if annual else ()):
                row[field + '_candidate'] = a[field]
                row[field + '_control'] = b[field]
            rows.append(row)
    details = pd.DataFrame(rows)
    groups = [*keys, 'comparison', 'candidate_arm', 'control_arm']
    summaries = []
    for key, group in details.groupby(groups, sort=True):
        case = dict(zip(groups, key))
        cohorts = {'ensemble': (-1,)} if group.member_seed.eq(-1).all() else {'all5': SEEDS, 'new4': SEEDS[1:]}
        for cohort, seeds in cohorts.items():
            selected = group.loc[group.member_seed.isin(seeds)]
            assert len(selected) == len(seeds) and set(selected.member_seed) == set(seeds)
            row = dict(**case, cohort=cohort, seed_count=len(seeds))
            for field in DELTA + (('cumulative_delta',) if annual else ()):
                values = selected[field]
                row.update({field+'_mean': values.mean(), field+'_std': values.std(ddof=1),
                            field+'_median': values.median(), field+'_min': values.min(), field+'_max': values.max(),
                            field+'_positive_count': int(values.gt(0).sum()), field+'_tie_count': int(values.eq(0).sum())})
            for field in CORE + (('cumulative',) if annual else ()):
                for side in ('candidate', 'control'):
                    values = selected[field+'_'+side]
                    row.update({field+'_'+side+'_mean': values.mean(), field+'_'+side+'_std': values.std(ddof=1),
                                field+'_'+side+'_min': values.min(), field+'_'+side+'_max': values.max()})
            summaries.append(row)
    return details, pd.DataFrame(summaries)


def block_comparisons(weekly):
    rows = []
    for key, group in weekly.groupby(BASE, sort=True):
        case = dict(zip(BASE, key))
        indexed = group.set_index(['arm', 'seed', 'date']).sort_index()
        for name, aa, sa, bb, sb, member in pairs_for_case():
            a, b = indexed.loc[(aa, sa)].sort_index(), indexed.loc[(bb, sb)].sort_index()
            pd.testing.assert_index_equal(a.index, b.index)
            rows.append(dict(**case, comparison=name, candidate_arm=aa, candidate_seed=sa,
                             control_arm=bb, control_seed=sb, member_seed=member,
                             **paired(a.net.to_numpy(), b.net.to_numpy())))
        direct = [indexed.loc[('B0_direct', seed)].sort_index() for seed in SEEDS]
        linear = [indexed.loc[('B0_linear', seed)].sort_index() for seed in SEEDS]
        for cohort, ids in {'all5': range(5), 'new4': range(1, 5)}.items():
            for i in ids:
                pd.testing.assert_index_equal(direct[0].index, direct[i].index)
                pd.testing.assert_index_equal(direct[0].index, linear[i].index)
            rows.append(dict(**case, comparison='mean_linear_vs_mean_direct', candidate_arm='B0_linear',
                             candidate_seed=-2, control_arm='B0_direct', control_seed=-2, member_seed=-2, cohort=cohort,
                             **paired(np.mean([linear[i].net.to_numpy() for i in ids], axis=0),
                                      np.mean([direct[i].net.to_numpy() for i in ids], axis=0))))
    return pd.DataFrame(rows)


def display(frame, annual=False):
    cols = (['year'] if annual else []) + ['arm', 'seed', 'ensemble',
            'cumulative' if annual else 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']
    shown = frame[cols].copy()
    shown['seed'] = shown.seed.map(lambda s: '等权排名集成' if s == -1 else str(s))
    for field in ('cagr', 'cumulative', 'max_drawdown', 'mean_turnover'):
        if field in shown:
            shown[field] = shown[field].map(lambda v: f'{v*100:.2f}%')
    shown.sharpe = shown.sharpe.map(lambda v: f'{v:.3f}')
    return shown.to_markdown(index=False)


def comparison_display(frame):
    cols = ['comparison', 'candidate_arm', 'control_arm', 'cohort', 'seed_count',
            'cagr_delta_mean', 'sharpe_delta_mean', 'mdd_improvement_mean', 'turnover_reduction_mean',
            'cagr_delta_positive_count', 'sharpe_delta_positive_count', 'mdd_improvement_positive_count',
            'turnover_reduction_positive_count']
    shown = frame[cols].copy()
    for field in ('cagr_delta_mean', 'mdd_improvement_mean', 'turnover_reduction_mean'):
        shown[field] = shown[field].map(lambda v: f'{v*100:+.3f}')
    return shown.to_markdown(index=False, floatfmt='.3f')


def publish(out=OUT):
    out = Path(out)
    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    path = report / 'weekly.parquet'
    weekly = validate(pd.read_parquet(path))
    assert len(weekly) == 32400
    metrics, years = calculate(weekly)
    assert len(metrics) == 144 and len(years) == 648
    singles = metrics.loc[~metrics.ensemble]
    single_years = years.loc[~years.ensemble]
    stability_keys = [*BASE, 'arm']
    stability = aggregate_stats(singles, stability_keys, CORE)
    annual_stability = aggregate_stats(single_years, [*stability_keys, 'year'], ('cumulative', *CORE))
    details, summary = comparisons(metrics)
    annual_details, annual_summary = comparisons(years, annual=True)
    blocks = block_comparisons(weekly)
    tables = [('metrics', metrics), ('yearly', years), ('stability', stability), ('yearly_stability', annual_stability),
              ('comparisons', details), ('comparison_summary', summary), ('yearly_comparisons', annual_details),
              ('yearly_comparison_summary', annual_summary), ('paired', blocks)]
    for name, table in tables:
        table.to_csv(report / (name + '.csv'), index=False)
    focus = 'phase == "test" and book == "LS50" and trade_bps == 10'
    stress = 'phase == "test" and book == "LS50" and trade_bps == 30'
    primary = metrics.query(focus).sort_values(['ensemble', 'seed', 'arm'])
    summary_main = summary.query(focus)
    conclusions = []
    for r in summary_main.query('comparison == "linear_vs_direct"').itertuples():
        conclusions.append(f'{r.cohort}：线性相对对应seed直接排序，CAGR较高{r.cagr_delta_positive_count}/{r.seed_count}、'
                           f'Sharpe较高{r.sharpe_delta_positive_count}/{r.seed_count}、回撤较低{r.mdd_improvement_positive_count}/{r.seed_count}；'
                           f'平均CAGR差{r.cagr_delta_mean*100:+.2f}个百分点，平均MDD改善{r.mdd_improvement_mean*100:+.2f}个百分点。')
    for arm in ARMS:
        r = metrics.query(focus + ' and ensemble').loc[lambda f: f.arm.eq(arm)].iloc[0]
        s = summary_main.loc[summary_main.comparison.eq('ensemble_vs_members') & summary_main.candidate_arm.eq(arm)
                             & summary_main.cohort.eq('all5')].iloc[0]
        conclusions.append(f'{arm}排名集成：CAGR {r.cagr*100:.2f}%、MDD {r.max_drawdown*100:.2f}%、'
                           f'Sharpe {r.sharpe:.3f}、周均换手{r.mean_turnover*100:.2f}%；'
                           f'CAGR高于{s.cagr_delta_positive_count}/5个自身单seed，MDD低于{s.mdd_improvement_positive_count}/5。')
    a, b = (metrics.query(focus + ' and ensemble').set_index('arm').loc[arm] for arm in ('B0_linear', 'B0_direct'))
    conclusions.append(f'线性排名集成减直接排名集成：CAGR {(a.cagr-b.cagr)*100:+.2f}个百分点，'
                       f'MDD改善{(b.max_drawdown-a.max_drawdown)*100:+.2f}个百分点，Sharpe差{a.sharpe-b.sharpe:+.3f}；'
                       '这些是同一历史路径的描述性差异，不等于未读市场期的可靠优势。')
    inputs = [Path(__file__), ROOT / 'scripts/report_rolling_anchor_seeds.py', path]
    inputs += [p for p in (out / 'input_manifest.json', out / 'rule_lock.json', out / 'all_validation_locked.json',
                          out / 'ensemble_lock.json') if p.exists()]
    hashes = {str(p): sha(p) for p in inputs + [report / (name+'.csv') for name, _ in tables]}
    blocks_main = blocks.query(focus)
    paragraphs = [
        '# B0旧线性精排五seed与等权排名集成：结果',
        '登记日期：2026-11-19 Asia/Shanghai。状态complete，五seed直接/线性及两个排名集成账本齐全。'
        '协议：[固定预算与对应OOF训练](research_20261119_linear_seed_ensemble_protocol.md)。'
        '父批：[旧线性首轮](research_20261118_tail_rerank_results.md)、'
        '[五seed主干](research_20261118_rolling_anchor_seeds_results.md)、'
        '[直接排名集成](research_20261119_rank_ensemble_results.md)。',
        '## 结论', *conclusions,
        'all5为42–46，new4为43–46；seed42参与旧线性发现阶段，新增四seed须单独观察。'
        '等权排名集成是重新选股执行后的净值，不能把单seed指标均值或周收益均值当成这一可执行组合。',
        '## 方法与评价边界',
        '五个B0各用自己的2010/2014截止模型产生滚动样本外分数，2010–2013/2014–2017两折，'
        '410输入周、408成熟监督周，保留SOURCE完整股票日期键左合并。缓存encoder_score先转float64，'
        '再沿原每周zscore，seed42与旧原分数及归一化一致；不读取跨折隐藏向量。'
        '原30特征加标准化分数、候选秩/N及与K位边界分差，共33维。',
        '旧线性33→1、零初始化、.25*tanh残差；长Top100/短Bottom50预筛，候选外保留原主干顺序。'
        '原pair收益幅度/边界权重、.01修正平方罚、AdamW .001/.01、12轮、日期等权完全保留。'
        '每seed多空头各自训练统计，仅用成熟OOF候选拟合；对应seed控制训练日期排列。'
        '训练短头排除OOF基线Top20，组合推理排除最终精排长20，S10无多排除；旧分布差异未改。',
        '各seed完整2018主干仍按原验证锁做多空独立三轮融合。线性每腿按153周完整验证10bp净Sharpe'
        '选12轮内单头，平局早轮；十头全锁后才生成本批历史精排结果，不按历史挑seed、头或修正强度。'
        '等权集成对同一完整可用池的完整秩取平均，先集成长20，再各seed在共同排除名单下重新取得'
        'Bottom50并用自己的统计/线性头精排，之后集成空侧。不混不同seed截断候选的局部秩。',
        '2018–2020验证153周，2021-01-08起历史297周，最后决策2026-10-23、退出11月2日。'
        'L20/S10各全资本，LS50为Top20多/Bottom10空各50%；交易10bp配8.35%年借券，压力30bp配12%。'
        '候选资格、流动性、执行、现金及缺失估值规则沿原管线。CAGR按持有日历跨度，年度收益为累计净收益，'
        'MDD含初始1，Sharpe按周sqrt52，换手是连续权重绝对变动周均；2026非全年。',
        '## 历史LS50：10bp十二策略', display(primary),
        '## 跨seed稳定性（不含集成）', stability_display(stability.query(focus)),
        '均值和样本std（ddof=1）描述训练随机性；不同seed共享市场路径，不能当五份独立市场样本。',
        '## 同seed及集成比较', comparison_display(summary_main),
        'CAGR/MDD改善/换手降低的平均差单位为百分点，Sharpe差无量纲；改善及胜出计数只计严格正值。'
        'ensemble_vs_members表示每条集成分别比较自身五个成员，ensemble_linear_vs_ensemble_direct为两个实际集成比较。',
        '## 历史LS50逐年四指标：10bp', display(years.query(focus).sort_values(['year','ensemble','seed','arm']), annual=True),
        '逐年每seed精确差值及all5/new4改善计数见yearly_comparisons.csv、yearly_comparison_summary.csv；'
        '逐年稳定性见yearly_stability.csv。年度累计收益以上表cumulative为准，年度CAGR仅在CSV作为补充。',
        '## 压力费用：30bp交易、12%年借券', display(metrics.query(stress).sort_values(['ensemble','seed','arm'])),
        '### 压力费用稳定性', stability_display(stability.query(stress)),
        '## 配对不确定性', blocks_main[['comparison','candidate_arm','candidate_seed','control_arm','control_seed',
        'mean_delta_bps','mean_lo_bps','mean_hi_bps','tail10_delta_bps','tail10_lo_bps','tail10_hi_bps']].to_markdown(index=False, floatfmt='.3f'),
        '沿原8周共同市场日期移动块重抽样，单位bp/周。mean_linear_vs_mean_direct是单seed周收益均值对照，'
        '不等于真实排名集成。历史已读、多方案比较且未校正多重比较，不能从区间或成员胜出个数推出普适优越性。',
        '## 验收与复现',
        '32400周账本、144全期和648年度指标均由原周账本重新计算，并以独立公式交叉检查收益、CAGR、MDD、'
        'Sharpe和换手；153/297日历逐案一致、无重复、费用分解通过。训练来源/归一化、锁、原直接账本及'
        '实际排名/排除规则需结合主脚本输入清单和独立执行审计，指标重算不能替代接线验证。',
        '复现：`python scripts/report_linear_seed_ensemble.py --out outputs/linear_seed_ensemble_v1`；'
        '`--self-check`仅跑合成指标、种子匹配和比较计数。完整三组合/双费用/验证及历史见report目录。'
        '源码与输入冻结于本批manifest；结果与权重仅本机，未异地归档。',
        '### 核心SHA256', *[f'- `{p}`：`{h}`' for p, h in hashes.items()],
        '## 限制',
        '本批为用户指定的已读历史复检；未更换数据切分、费用、训练预算、修正幅度或集成权重。'
        '固定幸存池、回溯行业/复权、代理执行和估值、历史资格不等于真实券源等原限制继承。'
        '未验证新未读市场期或真实成交；未部署、未扩seed或超参队列。']
    doc = ROOT / 'docs/research_20261119_linear_seed_ensemble_results.md'
    doc.write_text('\n\n'.join(paragraphs)+'\n', encoding='utf-8')
    write_json(report / 'complete.json', dict(status='complete', weekly_rows=len(weekly), metrics_rows=len(metrics),
               yearly_rows=len(years), seeds=list(SEEDS), source_sha256=sha(Path(__file__)),
               independent_metrics_audit='pass', evidence_sha256=hashes, results_sha256=sha(doc)))
    print('complete: five matched linear seeds, two rank ensembles, 32400 rows and independent metrics passed', flush=True)
    return metrics, years, stability, summary


def self_check():
    dates = pd.date_range('2018-01-05', periods=153, freq='W-FRI')
    base = pd.DataFrame(dict(date=dates, net=np.resize([.02,-.03,.01,.005],len(dates)),
                            turnover=np.linspace(.5,1,len(dates)), entry_at=dates+pd.Timedelta(days=3),
                            exit_at=dates+pd.Timedelta(days=10)))
    case = dict(phase='validation', book='LS50', trade_bps=10, borrow_annual=.0835)
    ledgers = []
    for seed in (-1, *SEEDS):
        for arm in ARMS:
            extra = (.0002 if arm == 'B0_linear' else .00002) if seed == -1 else (
                (seed-42)*.00001 + (.00003 if arm == 'B0_linear' else 0))
            ledgers.append(base.assign(**case, arm=arm, seed=seed, ensemble=seed == -1,
                                       net=base.net+extra, turnover=base.turnover-(.1 if arm == 'B0_linear' else 0)))
    weekly = pd.concat(ledgers, ignore_index=True)
    metrics, years = calculate(weekly)
    assert len(metrics) == 12 and len(years) == 36
    stable = aggregate_stats(metrics.loc[~metrics.ensemble], [*BASE,'arm'], CORE)
    assert len(stable) == 4 and set(stable.seed_count) == {4,5}
    details, summary = comparisons(metrics)
    assert len(details) == 16 and len(summary) == 7
    for cohort, count in [('all5',5),('new4',4)]:
        row = summary.loc[summary.comparison.eq('linear_vs_direct') & summary.cohort.eq(cohort)].iloc[0]
        assert row.cagr_delta_positive_count == count and row.turnover_reduction_positive_count == count
    row = summary.loc[summary.comparison.eq('ensemble_vs_members') & summary.candidate_arm.eq('B0_linear')
                      & summary.cohort.eq('all5')].iloc[0]
    assert row.cagr_delta_positive_count == 5
    annual, annual_summary = comparisons(years, annual=True)
    assert len(annual) == 48 and len(annual_summary) == 21
    blocks = block_comparisons(weekly)
    assert len(blocks) == 18
    row = blocks.loc[blocks.comparison.eq('ensemble_linear_vs_ensemble_direct')].iloc[0]
    np.testing.assert_allclose(row.mean_delta_bps,1.8,atol=1e-10)
    print('self-check passed: independent metrics; ensemble excluded from seed std; matched pairs and all5/new4 counts; annual deltas and common-date blocks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else publish(args.out)
