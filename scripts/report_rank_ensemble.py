"""Recompute rank-ensemble ledgers and compare every matched single-seed system."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_rolling_anchor_seeds import ROOT, checked_stats, paired, sha, write_json

OUT = ROOT / 'outputs/rank_ensemble_v1'
PRIOR = ROOT / 'outputs/rolling_anchor_seeds_v1/report'
SEEDS = (42, 43, 44, 45, 46)
ARMS = tuple(parent + '_' + mode for parent in ('B0', 'PAIR_REPLACE')
             for mode in ('direct', 'full', 'swiss6'))
KEYS = ['phase', 'book', 'arm', 'trade_bps', 'borrow_annual']
CORE = ('cagr', 'max_drawdown', 'sharpe', 'mean_turnover')
DELTAS = ('cagr_delta', 'sharpe_delta', 'mdd_improvement', 'turnover_reduction')


def validate(frame, single=False):
    frame = frame.copy()
    frame.date = pd.to_datetime(frame.date)
    assert set(frame.arm) == set(ARMS)
    assert set(frame.phase) == {'validation', 'test'}
    assert set(frame.book) == {'L20', 'S10', 'LS50'}
    assert set(frame.trade_bps) == {10, 30}
    assert not frame.duplicated((['seed'] if single else []) + KEYS + ['date']).any()
    if single:
        assert set(frame.seed) == set(SEEDS)
    elif 'member_count' in frame:
        assert frame.member_count.eq(5).all()
    np.testing.assert_allclose(frame.borrow_annual, frame.trade_bps.map({10: .0835, 30: .12}), rtol=0, atol=0)
    np.testing.assert_allclose(frame.net, frame.gross_ret-frame.trading_cost-frame.borrow_cost, rtol=0, atol=1e-12)
    return frame


def calculate(frame, single=False):
    metrics, yearly, schedules = [], [], {}
    keys = (['seed'] if single else []) + KEYS
    for key, ledger in frame.groupby(keys, sort=True):
        case = dict(zip(keys, key))
        ledger = ledger.sort_values('date')
        assert len(ledger) == {'validation': 153, 'test': 297}[case['phase']]
        if case['phase'] not in schedules:
            schedules[case['phase']] = ledger.date.to_numpy()
        np.testing.assert_array_equal(ledger.date, schedules[case['phase']])
        metrics.append(dict(**case, **checked_stats(ledger)))
        for year, part in ledger.groupby(ledger.date.dt.year):
            yearly.append(dict(**case, year=int(year), partial_year=year == 2026, **checked_stats(part)))
    return pd.DataFrame(metrics), pd.DataFrame(yearly)


def comparison_tables(ensemble, singles, keys=KEYS):
    indexed = singles.set_index([*keys, 'seed'])
    details, summaries = [], []
    for _, candidate in ensemble.iterrows():
        case = {k: candidate[k] for k in keys}
        reference = indexed.loc[tuple(candidate[k] for k in keys)]
        assert len(reference) == 5 and set(reference.index) == set(SEEDS)
        row = dict(**case, seed_count=5)
        for field in (('cumulative',) if 'year' in keys else ()) + CORE:
            values = reference[field]
            row.update({field + '_ensemble': candidate[field], field + '_single_mean': values.mean(),
                        field + '_single_std': values.std(ddof=1), field + '_single_median': values.median(),
                        field + '_single_min': values.min(), field + '_single_max': values.max()})
        for seed in SEEDS:
            baseline = reference.loc[seed]
            delta = dict(cagr_delta=candidate.cagr-baseline.cagr,
                         sharpe_delta=candidate.sharpe-baseline.sharpe,
                         mdd_improvement=baseline.max_drawdown-candidate.max_drawdown,
                         turnover_reduction=baseline.mean_turnover-candidate.mean_turnover)
            if 'year' in keys:
                delta['cumulative_delta'] = candidate.cumulative-baseline.cumulative
            details.append(dict(**case, seed=seed, **delta))
        matched = pd.DataFrame(details[-5:])
        for field in DELTAS + (('cumulative_delta',) if 'year' in keys else ()):
            values = matched[field]
            row.update({field + '_mean': values.mean(), field + '_min': values.min(),
                        field + '_max': values.max(), field + '_positive_count': int(values.gt(0).sum()),
                        field + '_tie_count': int(values.eq(0).sum())})
        summaries.append(row)
    return pd.DataFrame(details), pd.DataFrame(summaries)


def paired_tables(ensemble, singles):
    rows = []
    grouped = singles.set_index([*KEYS, 'seed', 'date']).sort_index()
    for key, ledger in ensemble.groupby(KEYS, sort=True):
        case = dict(zip(KEYS, key))
        ledger = ledger.sort_values('date').set_index('date')
        member_values = []
        for seed in SEEDS:
            baseline = grouped.loc[(*key, seed)].sort_index()
            pd.testing.assert_index_equal(ledger.index, baseline.index)
            member_values.append(baseline.net.to_numpy())
            rows.append(dict(**case, control='seed' + str(seed), seed=seed,
                             **paired(ledger.net.to_numpy(), baseline.net.to_numpy())))
        # The mean single return is only a comparison series, not the executable rank ensemble.
        rows.append(dict(**case, control='single_weekly_mean', seed=-1,
                         **paired(ledger.net.to_numpy(), np.mean(member_values, axis=0))))
    return pd.DataFrame(rows)


def display(frame, annual=False, seed=False):
    columns = (['seed'] if seed else []) + (['year'] if annual else []) + ['arm',
               'cumulative' if annual else 'cagr', 'max_drawdown', 'sharpe', 'mean_turnover']
    shown = frame[columns].copy()
    for field in ('cagr', 'cumulative', 'max_drawdown', 'mean_turnover'):
        if field in shown:
            shown[field] = shown[field].map(lambda v: f'{v*100:.2f}%')
    shown.sharpe = shown.sharpe.map(lambda v: f'{v:.3f}')
    return shown.to_markdown(index=False)


def summary_display(summary):
    rows = []
    for r in summary.itertuples():
        row = [r.arm]
        for field in CORE:
            scale = 1 if field == 'sharpe' else 100
            row += [f'{getattr(r, field+"_ensemble")*scale:.3f}',
                    f'{getattr(r, field+"_single_mean")*scale:.3f} ± {getattr(r, field+"_single_std")*scale:.3f}',
                    f'[{getattr(r, field+"_single_min")*scale:.3f}, {getattr(r, field+"_single_max")*scale:.3f}]']
        row += [r.cagr_delta_positive_count, r.mdd_improvement_positive_count,
                r.sharpe_delta_positive_count, r.turnover_reduction_positive_count]
        rows.append(row)
    names = ['arm']
    for name in ('CAGR', 'MDD', 'Sharpe', '周均换手'):
        names += [name+'集成', name+'单seed均值±std', name+'单seed范围']
    names += ['CAGR胜出/5', 'MDD较低/5', 'Sharpe胜出/5', '换手较低/5']
    return pd.DataFrame(rows, columns=names).to_markdown(index=False)


def publish(out=OUT):
    out = Path(out)
    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    path = report / 'weekly.parquet'
    prior_path = PRIOR / 'weekly.parquet'
    marker = json.loads((PRIOR / 'complete.json').read_text(encoding='utf-8'))
    assert marker['status'] == 'complete'
    assert marker['evidence_sha256'][str(prior_path)] == sha(prior_path)
    weekly = validate(pd.read_parquet(path))
    original = pd.read_parquet(prior_path)
    singles = validate(original.loc[original.arm.isin(ARMS)], single=True)
    assert len(weekly) == 16200 and len(singles) == 81000
    metrics, years = calculate(weekly)
    single_metrics, single_years = calculate(singles, single=True)
    assert len(metrics) == 72 and len(years) == 324
    assert len(single_metrics) == 360 and len(single_years) == 1620
    details, summary = comparison_tables(metrics, single_metrics)
    annual_details, annual_summary = comparison_tables(years, single_years, [*KEYS, 'year'])
    blocks = paired_tables(weekly, singles)
    tables = [('metrics', metrics), ('yearly', years), ('single_metrics', single_metrics),
              ('single_yearly', single_years), ('comparisons', details), ('comparison_summary', summary),
              ('yearly_comparisons', annual_details), ('yearly_comparison_summary', annual_summary), ('paired', blocks)]
    for name, table in tables:
        table.to_csv(report / (name + '.csv'), index=False)
    focus = 'phase == "test" and book == "LS50" and trade_bps == 10'
    primary = metrics.query(focus).sort_values('arm')
    comparison = summary.query(focus).sort_values('arm')
    stress = 'phase == "test" and book == "LS50" and trade_bps == 30'
    conclusions = []
    for r in comparison.itertuples():
        conclusions.append(f'{r.arm}：集成年化{r.cagr_ensemble*100:.2f}%、MDD {r.max_drawdown_ensemble*100:.2f}%、'
                           f'Sharpe {r.sharpe_ensemble:.3f}、周均换手{r.mean_turnover_ensemble*100:.2f}%；'
                           f'MDD低于{r.mdd_improvement_positive_count}/5个单seed，'
                           f'较单seed均值变化{(r.max_drawdown_ensemble-r.max_drawdown_single_mean)*100:+.2f}个百分点，'
                           f'CAGR高于{r.cagr_delta_positive_count}/5、Sharpe高于{r.sharpe_delta_positive_count}/5。')
    inputs = [Path(__file__), ROOT / 'scripts/report_rolling_anchor_seeds.py',
              path, prior_path, PRIOR / 'complete.json']
    inputs += [p for p in (out / 'input_manifest.json', out / 'ensemble_lock.json') if p.exists()]
    hashes = {str(p): sha(p) for p in inputs + [report / (name + '.csv') for name, _ in tables]}
    paragraphs = ['# 五seed等权排名集成：结果',
        '登记日期：2026-11-19 Asia/Shanghai。状态complete，六条排名集成路径、双费用及完整验证/历史账本齐全。'
        '协议：[固定排名集成规则](research_20261119_rank_ensemble_protocol.md)。'
        '父批：[五seed单模型结果](research_20261118_rolling_anchor_seeds_results.md)。',
        '## 回撤与收益结论', *conclusions,
        '这里是真实的排名等权集成后选股并回放所得净值，不是五seed指标或净收益的简单平均。'
        '单seed均值/std/范围仅作描述对照，胜出个数不含平局；MDD改善、换手减少以正数为较好。',
        '## 方法与评价口径',
        'seed42–46全部保留，B0与替换softIC pair分别保留直接排序、全比较和六轮瑞士。'
        '每个seed在共同事前可用池内将最佳为1的唯一排名r转为q=(r-1)/(N-1)，N=1时为0，'
        '按五seed的q算术均值升序选股，最终并列按symbol打破；池不同或缺成员拒绝，不取交集。'
        '直接排序沿各seed原验证锁的多空三轮融合，长降序、短升序；不平均原始logit、向量或参数。',
        '先集成长排名选Top20，再对各seed共同排除最终集成长20后的空池重新执行原裁判/赛制，'
        '然后集成空排名选10；S10使用无多头排除的空池。全截面流动性前40%和历史资格规则不变。'
        '不能沿用各seed自己多头名单所对应的LS50空池缓存。Swiss首配seed仍固定42。',
        '没有新训练或重新选轮。主干/裁判来自各seed对应2010/2014滚动样本外向量及原选择锁，'
        '410输入/408成熟元训练周、128个固定2008–2009历史锚点余弦坐标均沿父批；'
        '最终完整2018主干第8轮提供精排表示。每个seed各自使用自己的表示和head，未跨模型混用坐标。',
        '完整2018–2020验证153周，历史2021-01-08起297周，最后决策2026-10-23、退出11月2日。'
        'L20/S10各全资本，LS50为Top20多/Bottom10空各50%。10bp交易费配8.35%年借券，'
        '压力30bp配12%；执行、现金、缺失估值规则沿原run_book。年度收益是累计，MDD含初始1，'
        'Sharpe按周sqrt52，周均换手是实际连续权重绝对变化之和；2026为非全年。',
        '## 历史LS50：10bp集成及单seed对照', summary_display(comparison),
        '上表CAGR、MDD、换手以%为单位，Sharpe无量纲；样本std采用ddof=1。',
        '### 各自五个单seed', display(single_metrics.query(focus).sort_values(['arm','seed']), seed=True),
        '## 历史LS50逐年四指标：10bp', display(years.query(focus).sort_values(['year','arm']), annual=True),
        '### 逐年相对单seed范围与胜出个数', summary_display(annual_summary.query(focus).sort_values(['year','arm']).assign(
            arm=lambda f: f.year.astype(str) + '/' + f.arm)),
        '逐年cumulative累计收益对照及每个seed的精确差值另见yearly_comparisons.csv，'
        '上表CAGR列是各年按实际日历年化，仅作补充；年度累计收益以上一张表为准。',
        '## 压力费用LS50：30bp交易、12%年借券',
        summary_display(summary.query(stress).sort_values('arm')),
        '## 配对不确定性',
        blocks.query(focus)[['arm','control','mean_delta_bps','mean_lo_bps','mean_hi_bps',
                             'tail10_delta_bps','tail10_lo_bps','tail10_hi_bps']].to_markdown(index=False, floatfmt='.3f'),
        '配对区间沿原5000次8周移动块重抽样，单位bp/周；保持相同日期共同重抽。'
        'single_weekly_mean只是五单seed周净收益均值对照，不等于本次可执行排名集成。'
        '所有seed共享同一市场路径，不是五份独立市场样本；区间未做多重比较校正。',
        '## 验收与复现',
        '六条路径共16200行，72条全期与324条年度结果；五单seed对照81000行均重新计算。'
        '153/297日历逐案一致、无重复，net=gross-trading-borrow通过。年度/全期收益、CAGR、MDD、'
        'Sharpe、换手由周账本重算并用独立公式交叉检查。排名、同池与模型身份的执行验收见主脚本及manifest，'
        '本报告不以指标重算代替输入/排序审计。',
        '复现：`python scripts/report_rank_ensemble.py --out outputs/rank_ensemble_v1`；'
        '`--self-check`仅跑合成账本和比较计数测试。完整L20/S10/LS50、验证/历史、双费用见report目录的'
        'metrics.csv、yearly.csv、single_metrics.csv、single_yearly.csv、comparisons.csv、comparison_summary.csv、'
        'yearly_comparisons.csv、yearly_comparison_summary.csv、paired.csv。',
        '### 核心SHA256', *[f'- `{p}`：`{h}`' for p,h in hashes.items()],
        '## 限制',
        '历史已在父批读过，本次是用户指定的探索性复检；不按历史重新选seed、权重或赛制。'
        '固定幸存池、回溯行业/复权、代理成交/估值及资格不等于真实券源等限制继承。'
        '未验证新未读市场期或真实成交，仅本机、未异地归档，未部署、未扩训练或调参队列。']
    doc = ROOT / 'docs/research_20261119_rank_ensemble_results.md'
    doc.write_text('\n\n'.join(paragraphs) + '\n', encoding='utf-8')
    write_json(report / 'complete.json', dict(status='complete', weekly_rows=len(weekly), metrics_rows=len(metrics),
               yearly_rows=len(years), seeds=list(SEEDS), source_sha256=sha(Path(__file__)),
               independent_metrics_audit='pass', evidence_sha256=hashes, results_sha256=sha(doc)))
    print('complete: six rank ensembles, 16200 rows, independently checked metrics and matched seed comparisons', flush=True)
    return metrics, years, summary


def self_check():
    dates = pd.date_range('2021-01-01', periods=24, freq='W-FRI')
    base = pd.DataFrame(dict(date=dates, net=np.resize([.02,-.03,.01,.005],24), turnover=np.linspace(.5,1,24),
                            entry_at=dates+pd.Timedelta(days=3), exit_at=dates+pd.Timedelta(days=10)))
    case = dict(phase='validation', book='LS50', arm='B0_direct', trade_bps=10, borrow_annual=.0835)
    candidate = base.assign(**case)
    metrics = pd.DataFrame([dict(**case, **checked_stats(candidate))])
    singles, values = [], []
    for seed in SEEDS:
        ledger = base.assign(net=base.net-(seed-41)*.0001, turnover=base.turnover+.1, seed=seed, **case)
        singles.append(ledger)
        values.append(dict(seed=seed, **case, **checked_stats(ledger)))
    details, summary = comparison_tables(metrics, pd.DataFrame(values))
    assert len(details)==5 and len(summary)==1
    assert summary.iloc[0].cagr_delta_positive_count==5
    assert summary.iloc[0].turnover_reduction_positive_count==5
    np.testing.assert_allclose(summary.iloc[0].cagr_single_std, pd.DataFrame(values).cagr.std(ddof=1))
    blocks = paired_tables(candidate, pd.concat(singles))
    assert len(blocks)==6 and set(blocks.seed)=={-1,*SEEDS}
    np.testing.assert_allclose(blocks.query('seed == -1').iloc[0].mean_delta_bps,3.,atol=1e-9)
    print('self-check passed: independent metrics, matched seed deltas/counts/std and common-date blocks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else publish(args.out)
