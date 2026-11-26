"""Report aligned-representation rerankers against frozen direct/raw-linear controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_linear_seed_ensemble import calculate, display, comparison_display
from report_rolling_anchor_seeds import ROOT, aggregate_stats, paired, sha, stability_display, write_json

OUT = ROOT / 'outputs/anchor_linear_seeds_v1'
SEEDS = (42, 43, 44, 45, 46)
CONTROLS = ('B0_direct', 'B0_linear')
NEW = ('B0_anchor_linear', 'B0_raw_anchor_linear')
FULL = (*CONTROLS, *NEW)
AUX = ('B0_anchor_mlp', 'B0_anchor_full', 'B0_anchor_swiss6', 'B0_anchor_elimination')
LEGACY = dict(zip(AUX, ('B0_legacy_mlp', 'B0_legacy_full', 'B0_legacy_swiss6', 'B0_legacy_elimination')))
BASE = ['phase', 'book', 'trade_bps', 'borrow_annual']
CORE = ('cagr', 'max_drawdown', 'sharpe', 'mean_turnover')
DELTA = ('cagr_delta', 'sharpe_delta', 'mdd_improvement', 'turnover_reduction')


def validate(frame, legacy=False):
    frame = frame.copy()
    frame.date = pd.to_datetime(frame.date)
    assert frame.ensemble.eq(frame.seed.eq(-1)).all()
    assert not frame.duplicated([*BASE, 'arm', 'seed', 'date']).any()
    np.testing.assert_allclose(frame.borrow_annual, frame.trade_bps.map({10: .0835, 30: .12}), rtol=0, atol=0)
    np.testing.assert_allclose(frame.net, frame.gross_ret-frame.trading_cost-frame.borrow_cost, rtol=0, atol=1e-12)
    cases = {(phase, book, fee) for phase in ('validation', 'test')
             for book in ('L20', 'S10', 'LS50') for fee in (10, 30)}
    arms = tuple(sorted(set(frame.arm))) if legacy else (*FULL, *AUX)
    assert set(frame.arm) == set(arms)
    if legacy:
        assert set(arms).issubset(set(LEGACY.values())) and arms
    else:
        assert len(frame) == 75600
    for arm in arms:
        seeds = (-1, *SEEDS) if arm in FULL else (42,)
        part = frame.loc[frame.arm.eq(arm)]
        assert set(part.seed) == set(seeds), arm
        for seed in seeds:
            member = part.loc[part.seed.eq(seed)]
            assert set(member[['phase', 'book', 'trade_bps']].itertuples(index=False, name=None)) == cases
    return frame


def pair_specs(legacy_arms=()):
    pairs = []
    for candidate in NEW:
        for control in CONTROLS:
            pairs += [('new_vs_control', candidate, seed, control, seed, seed) for seed in SEEDS]
            pairs.append(('ensemble_new_vs_control', candidate, -1, control, -1, -1))
    for arm in FULL:
        pairs += [('ensemble_vs_members', arm, -1, arm, seed, seed) for seed in SEEDS]
    for arm in AUX:
        pairs += [('auxiliary_vs_control', arm, 42, control, 42, 42) for control in CONTROLS]
        if LEGACY[arm] in legacy_arms:
            pairs.append(('migration_vs_legacy', arm, 42, LEGACY[arm], 42, 42))
    return pairs


def comparisons(metrics, annual=False, legacy_arms=()):
    keys = [*BASE, 'year'] if annual else BASE
    rows = []
    for key, group in metrics.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        indexed = group.set_index(['arm', 'seed']).sort_index()
        assert indexed.index.is_unique
        for name, aa, sa, bb, sb, member in pair_specs(legacy_arms):
            a, b = indexed.loc[(aa, sa)], indexed.loc[(bb, sb)]
            row = dict(**case, comparison=name, candidate_arm=aa, candidate_seed=sa,
                       control_arm=bb, control_seed=sb, member_seed=member,
                       cagr_delta=a.cagr-b.cagr, sharpe_delta=a.sharpe-b.sharpe,
                       mdd_improvement=b.max_drawdown-a.max_drawdown,
                       turnover_reduction=b.mean_turnover-a.mean_turnover)
            if annual:
                row['cumulative_delta'] = a.cumulative-b.cumulative
            for field in CORE + (('cumulative',) if annual else ()):
                row[field+'_candidate'], row[field+'_control'] = a[field], b[field]
            rows.append(row)
    details = pd.DataFrame(rows)
    summaries = []
    for key, group in details.groupby([*keys, 'comparison', 'candidate_arm', 'control_arm'], sort=True):
        case = dict(zip([*keys, 'comparison', 'candidate_arm', 'control_arm'], key))
        members = set(group.member_seed)
        if members == {-1}:
            cohorts = {'ensemble': (-1,)}
        elif members == {42}:
            cohorts = {'discovery42': (42,)}
        else:
            assert members == set(SEEDS)
            cohorts = {'all5': SEEDS, 'new4': SEEDS[1:]}
        for cohort, seeds in cohorts.items():
            selected = group.loc[group.member_seed.isin(seeds)]
            assert len(selected) == len(seeds)
            row = dict(**case, cohort=cohort, seed_count=len(seeds))
            for field in DELTA + (('cumulative_delta',) if annual else ()):
                values = selected[field]
                row.update({field+'_mean': values.mean(), field+'_std': values.std(ddof=1),
                            field+'_min': values.min(), field+'_max': values.max(),
                            field+'_positive_count': int(values.gt(0).sum()), field+'_tie_count': int(values.eq(0).sum())})
            summaries.append(row)
    return details, pd.DataFrame(summaries)


def block_comparisons(weekly, legacy_arms=()):
    rows = []
    for key, group in weekly.loc[weekly.phase.eq('test')].groupby(BASE, sort=True):
        case = dict(zip(BASE, key))
        indexed = group.set_index(['arm', 'seed', 'date']).sort_index()
        for name, aa, sa, bb, sb, member in pair_specs(legacy_arms):
            a, b = indexed.loc[(aa, sa)].sort_index(), indexed.loc[(bb, sb)].sort_index()
            pd.testing.assert_index_equal(a.index, b.index)
            rows.append(dict(**case, comparison=name, candidate_arm=aa, candidate_seed=sa,
                             control_arm=bb, control_seed=sb, member_seed=member,
                             **paired(a.net.to_numpy(), b.net.to_numpy())))
        for candidate in NEW:
            for control in CONTROLS:
                for cohort, seeds in {'all5': SEEDS, 'new4': SEEDS[1:]}.items():
                    members = [indexed.loc[(arm, seed)].sort_index() for arm in (candidate, control) for seed in seeds]
                    for member in members[1:]:
                        pd.testing.assert_index_equal(members[0].index, member.index)
                    n = len(seeds)
                    rows.append(dict(**case, comparison='single_weekly_mean', candidate_arm=candidate,
                        candidate_seed=-2, control_arm=control, control_seed=-2, member_seed=-2, cohort=cohort,
                        **paired(np.mean([f.net.to_numpy() for f in members[:n]], axis=0),
                                 np.mean([f.net.to_numpy() for f in members[n:]], axis=0))))
    return pd.DataFrame(rows)


def check_controls(weekly):
    previous = pd.read_parquet(ROOT/'outputs/linear_seed_ensemble_v1/report/weekly.parquet')
    keys = [*BASE, 'arm', 'seed', 'date']
    current = weekly.loc[weekly.arm.isin(CONTROLS)].sort_values(keys).reset_index(drop=True)
    previous.date = pd.to_datetime(previous.date)
    previous = previous.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(current[keys], previous[keys])
    for column in ('net', 'gross_ret', 'turnover', 'trading_cost', 'borrow_cost'):
        np.testing.assert_array_equal(current[column], previous[column])


def publish(out=OUT):
    out, report = Path(out), Path(out)/'report'
    path = report/'weekly.parquet'
    weekly = validate(pd.read_parquet(path))
    check_controls(weekly)
    metrics, years = calculate(weekly)
    assert len(metrics) == 336 and len(years) == 1512
    selected = metrics.arm.isin(FULL) & ~metrics.ensemble
    yearly_selected = years.arm.isin(FULL) & ~years.ensemble
    stable_keys = [*BASE, 'arm']
    stability = aggregate_stats(metrics.loc[selected], stable_keys, CORE)
    yearly_stability = aggregate_stats(years.loc[yearly_selected], [*stable_keys, 'year'], ('cumulative', *CORE))
    legacy_path = report/'legacy_weekly.parquet'
    legacy_arms, compared_weekly, compared_metrics, compared_years = (), weekly, metrics, years
    tables = dict(metrics=metrics, yearly=years, stability=stability, yearly_stability=yearly_stability)
    if legacy_path.exists():
        legacy = validate(pd.read_parquet(legacy_path), legacy=True)
        legacy_metrics, legacy_years = calculate(legacy)
        legacy_arms = tuple(sorted(set(legacy.arm)))
        compared_weekly = pd.concat([weekly, legacy], ignore_index=True)
        compared_metrics = pd.concat([metrics, legacy_metrics], ignore_index=True)
        compared_years = pd.concat([years, legacy_years], ignore_index=True)
        tables.update(legacy_metrics=legacy_metrics, legacy_yearly=legacy_years)
    details, summary = comparisons(compared_metrics, legacy_arms=legacy_arms)
    annual, annual_summary = comparisons(compared_years, annual=True, legacy_arms=legacy_arms)
    blocks = block_comparisons(compared_weekly, legacy_arms)
    tables.update(comparisons=details, comparison_summary=summary, yearly_comparisons=annual,
                  yearly_comparison_summary=annual_summary, paired=blocks)
    for name, table in tables.items():
        table.to_csv(report/(name+'.csv'), index=False)
    focus = 'phase == "test" and book == "LS50" and trade_bps == 10'
    stress = 'phase == "test" and book == "LS50" and trade_bps == 30'
    conclusions = []
    for r in summary.query(focus+' and comparison == "new_vs_control"').itertuples():
        conclusions.append(f'{r.candidate_arm} 对 {r.control_arm}，{r.cohort}：年化较高'
            f'{r.cagr_delta_positive_count}/{r.seed_count}、Sharpe较高{r.sharpe_delta_positive_count}/{r.seed_count}、'
            f'回撤较低{r.mdd_improvement_positive_count}/{r.seed_count}；平均年化差{r.cagr_delta_mean*100:+.2f}、'
            f'MDD改善{r.mdd_improvement_mean*100:+.2f}个百分点。')
    for r in summary.query(focus+' and comparison == "ensemble_new_vs_control"').itertuples():
        conclusions.append(f'{r.candidate_arm}集成 对 {r.control_arm}集成：年化差{r.cagr_delta_mean*100:+.2f}、'
            f'MDD改善{r.mdd_improvement_mean*100:+.2f}个百分点，Sharpe差{r.sharpe_delta_mean:+.3f}。')
    inputs = [Path(__file__), ROOT/'scripts/report_linear_seed_ensemble.py', ROOT/'scripts/report_rolling_anchor_seeds.py',
              path, *[out/name for name in ('input_manifest.json', 'rule_lock.json', 'all_validation_locked.json',
                                           'specs.json', 'representation_manifest.json')]]
    for file in inputs:
        assert file.is_file(), file
        if file.suffix == '.json':
            json.loads(file.read_text(encoding='utf8'))
    inputs += [p for p in out.rglob('*') if p.is_file() and p.parent != report and (
        p.suffix == '.pt' or ('lock' in p.name and p.suffix == '.json') or p.name.endswith('ranks.parquet'))]
    if legacy_path.exists():
        inputs.append(legacy_path)
    hashes = {str(p):sha(p) for p in sorted(set(inputs)) + [report/(name+'.csv') for name in tables]}
    doc = ROOT/'docs/research_20261119_anchor_linear_seeds_results.md'
    text = [
        '# B0对齐128维精排五seed与排名集成：结果',
        '2026-11-19 Asia/Shanghai。状态complete。[冻结协议](research_20261119_anchor_linear_seeds_protocol.md)。',
        '## 结论', *conclusions,
        '以上为已读历史的描述性配对结果，不按收益或回撤挑选新权重、删除seed或更换选轮。'
        'all5为42–46，new4为43–46。五seed共享市场路径，不是五份独立市场验证。',
        '## 输入、预算与样本外边界',
        '128维表示是同一组历史输入锚点的余弦相似度，不是把不同折原始向量直接拼接或假设任意几何漂移已消除。'
        '各seed自己的2010/2014截止e8编码器产生2010–2013/2014–2017滚动样本外输入；'
        '2018最终主干在验证及历史按原多空各自三轮锁，分别计算同锚点相似度再平均。'
        '相似度不变性消除共同正交旋转/置换，不能保证模型语义几何完全相同。',
        '两组新线性分别为128锚点表示加3项分数/排名信息（131维），以及30原特征加上述输入（161维）。'
        '旧线性为33维。长Top100/短Bottom50候选池、候选优先及池外原顺序、边界/收益差加权pair损失、'
        '.25*tanh残差、.01残差罚、日期等权标准化、AdamW .001/.01、408成熟周和12轮预算保持一致。'
        '额外MLP及同裁判全比较/Swiss6/淘汰赛为seed42迁移核对，不包装成五seed稳定性。',
        '全部24个新头的选择先于本批历史结果，分腿按153周验证10bp净Sharpe选轮，平局早优。'
        '两组线性各自五seed等权平均完整共同池秩；先取集成长20，再按共同多头排除名单重算各成员空侧排名。'
        'S10不排多头。单seed均值、周收益均值和实际重新选股排名集成分开报告。',
        '训练截止2018-01-01；2018–2020验证153周，2021-01-08至2026-10-23历史297周，末次退出2026-11-02。'
        'L20/S10各满名义预算，LS50各50%；主费10bp＋8.35%年借券，压力30bp＋12%。'
        '年度收益为累计，MDD包含初始1，Sharpe按周sqrt52，周均双边换手跨年连续；2026为部分年。',
        '## 主费用：LS50全期', display(metrics.query(focus).sort_values(['ensemble', 'seed', 'arm'])),
        '## 跨seed稳定性', stability_display(stability.query(focus)),
        '## 配对改善与集成对成员', comparison_display(summary.query(focus)),
        '## 主费用：逐年四指标', display(years.query(focus).sort_values(['year', 'ensemble', 'seed', 'arm']), annual=True),
        '逐年各seed配对差、all5/new4改善数量和年度稳定性见yearly_comparisons.csv、yearly_comparison_summary.csv及yearly_stability.csv。',
        '## 压力费用：LS50全期', display(metrics.query(stress).sort_values(['ensemble', 'seed', 'arm'])),
        '## 配对区间', blocks.query(focus).to_markdown(index=False, floatfmt='.3f'),
        '区间使用同周8周移动块5000次重抽样，单位bp/周；只对历史计算。single_weekly_mean为成员周收益均值差，'
        '不是实际可执行排名集成；未校正多重比较，区间跨零不能解释为严格等效。',
        '## 旧方法迁移对照',
        ('原MLP/候选裁判的同赛制参考从独立legacy_weekly.parquet列入，见legacy_metrics.csv与migration_vs_legacy配对。'
         '除输入迁移还须结合协议核对表示来源和选轮，不直接当纯架构因果效应。'
         if legacy_arms else '本次未提供旧MLP/旧候选裁判的同方法周账本，仅列对直接/旧线性seed42的参考，不能把该差额全归为输入迁移效果。'),
        '## 验收与复现',
        '75600周账本、336全期和1512年度主指标覆盖全部预注册路径；日期、费用分解与独立指标公式交叉检查通过。'
        '原直接/旧线性两个控制的五seed及集成账本逐列精确匹配原归档；表示来源、训练预算、checkpoint、'
        '选轮锁及排名排除接线须结合主运行器审计，指标重算不能替代来源验收。',
        '`python scripts/report_anchor_linear_seeds.py --out outputs/anchor_linear_seeds_v1`；'
        '`--self-check`仅核合成指标、样本配对、稳定性分组和区间方向。完整三组合两费档见report CSV。',
        '## 证据与限制',
        *[f'- `{p}`：`{h}`' for p,h in hashes.items() if Path(p).name in ('input_manifest.json', 'weekly.parquet', 'metrics.csv', 'all_validation_locked.json', 'representation_manifest.json')],
        '权重及原始产物仅本机，未异地归档。历史已经反复读取；固定幸存池、回溯行业/复权、缺失及受阻成交估值代理、'
        '资格不等于真实券源等限制继承。尚未验证未读市场期或真实成交，未部署或扩大超参搜索。']
    doc.write_text('\n\n'.join(text)+'\n', encoding='utf8')
    write_json(report/'complete.json', dict(status='complete', weekly_rows=len(weekly), metrics_rows=len(metrics),
        yearly_rows=len(years), independent_metrics_audit='pass', seeds=list(SEEDS),
        evidence_sha256=hashes, results_sha256=sha(doc), source_sha256=sha(Path(__file__))))
    print('complete: aligned-representation rerankers, five-seed ensembles and auxiliary migration reports', flush=True)


def self_check():
    dates = pd.date_range('2021-01-08', periods=297, freq='W-FRI')
    base = pd.DataFrame(dict(date=dates, net=np.resize([.02,-.03,.01,.005],len(dates)),
        turnover=np.linspace(.5,1,len(dates)), entry_at=dates+pd.Timedelta(days=3), exit_at=dates+pd.Timedelta(days=10)))
    ledgers = []
    case = dict(phase='test', book='LS50', trade_bps=10, borrow_annual=.0835)
    for arm in (*FULL, *AUX):
        for seed in ((-1,*SEEDS) if arm in FULL else (42,)):
            extra = .0002 if arm in NEW else .0001 if arm in AUX else 0.
            ledgers.append(base.assign(**case, arm=arm, seed=seed, ensemble=seed==-1,
                                      net=base.net+extra, turnover=base.turnover-(.1 if arm in NEW else 0)))
    weekly = pd.concat(ledgers, ignore_index=True)
    metrics, years = calculate(weekly)
    assert len(metrics)==28 and len(years)==168
    stable = aggregate_stats(metrics.loc[metrics.arm.isin(FULL)&~metrics.ensemble], [*BASE,'arm'], CORE)
    assert len(stable)==8 and set(stable.seed_count)=={4,5}
    details, summary = comparisons(metrics)
    assert len(details)==52
    for cohort,count in (('all5',5),('new4',4)):
        selected = summary.loc[summary.comparison.eq('new_vs_control')&summary.cohort.eq(cohort)]
        assert len(selected)==4 and selected.cagr_delta_positive_count.eq(count).all()
        assert selected.turnover_reduction_positive_count.eq(count).all()
    assert summary.loc[summary.candidate_arm.isin(AUX)].cohort.eq('discovery42').all()
    annual, annual_summary = comparisons(years, annual=True)
    assert len(annual)==len(details)*6 and 'cumulative_delta_mean' in annual_summary
    blocks = block_comparisons(weekly)
    assert len(blocks)==60
    np.testing.assert_allclose(blocks.loc[blocks.comparison.eq('single_weekly_mean'),'mean_delta_bps'],2.,atol=1e-10)
    print('self-check passed: independent metrics, complete paired comparisons, all5/new4, auxiliary isolation, annual deltas and common-date blocks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else publish(args.out)
