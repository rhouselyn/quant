"""Matched raw-feature linear rerankers for three financial backbone families."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_linear_seed_ensemble import calculate, display, comparison_display
from report_rolling_anchor_seeds import ROOT, aggregate_stats, paired, sha, stability_display, write_json

OUT=ROOT/'outputs/pseries_linear_seeds_v1'
FAMILIES=('P4','P6','P4_MUON_SQRELU')
ARMS=tuple(f'{family}_{mode}' for family in FAMILIES for mode in ('direct','linear'))
SEEDS=(42,43,44,45,46)
BASE=['phase','book','trade_bps','borrow_annual']
CORE=('cagr','max_drawdown','sharpe','mean_turnover')
DELTA=('cagr_delta','sharpe_delta','mdd_improvement','turnover_reduction')
B0_REFERENCE=ROOT/'outputs/linear_seed_ensemble_v1/report/weekly.parquet'


def validate(frame,reference=False):
    frame=frame.copy();frame.date=pd.to_datetime(frame.date)
    assert frame.ensemble.isin([True,False]).all() and frame.ensemble.eq(frame.seed.eq(-1)).all()
    assert not frame.duplicated([*BASE,'arm','seed','date']).any()
    np.testing.assert_allclose(frame.borrow_annual,frame.trade_bps.map({10:.0835,30:.12}),rtol=0,atol=0)
    np.testing.assert_allclose(frame.net,frame.gross_ret-frame.trading_cost-frame.borrow_cost,rtol=0,atol=1e-12)
    arms=('B0_direct','B0_linear') if reference else ARMS
    assert set(frame.arm)==set(arms)
    assert len(frame)==(32400 if reference else 97200)
    cases={(phase,book,fee) for phase in ('validation','test') for book in ('L20','S10','LS50') for fee in (10,30)}
    for arm in arms:
        part=frame.loc[frame.arm.eq(arm)]
        assert set(part.seed)=={-1,*SEEDS}
        for seed in (-1,*SEEDS):
            member=part.loc[part.seed.eq(seed)]
            assert set(member[['phase','book','trade_bps']].itertuples(index=False,name=None))==cases
    return frame


def pair_specs(reference=False):
    pairs=[]
    for family in FAMILIES:
        direct,linear=f'{family}_direct',f'{family}_linear'
        pairs += [('linear_vs_direct',linear,seed,direct,seed,seed) for seed in SEEDS]
        pairs.append(('ensemble_linear_vs_direct',linear,-1,direct,-1,-1))
        for arm in (direct,linear):
            pairs += [('ensemble_vs_members',arm,-1,arm,seed,seed) for seed in SEEDS]
    pairs += [('cross_family_system', 'P4_MUON_SQRELU_linear',seed,'P4_linear',seed,seed) for seed in SEEDS]
    pairs.append(('cross_family_ensemble_system','P4_MUON_SQRELU_linear',-1,'P4_linear',-1,-1))
    if reference:
        for family in FAMILIES:
            for mode in ('direct','linear'):
                pairs.append(('B0_ensemble_reference',f'{family}_{mode}',-1,f'B0_{mode}',-1,-1))
    return pairs


def comparisons(metrics,annual=False,reference=False):
    keys=[*BASE,'year'] if annual else BASE
    details=[]
    for key,group in metrics.groupby(keys,sort=True):
        case=dict(zip(keys,key));indexed=group.set_index(['arm','seed']).sort_index()
        assert indexed.index.is_unique
        for name,aa,sa,bb,sb,member in pair_specs(reference):
            a,b=indexed.loc[(aa,sa)],indexed.loc[(bb,sb)]
            row=dict(**case,comparison=name,candidate_arm=aa,candidate_seed=sa,control_arm=bb,control_seed=sb,
                member_seed=member,cagr_delta=a.cagr-b.cagr,sharpe_delta=a.sharpe-b.sharpe,
                mdd_improvement=b.max_drawdown-a.max_drawdown,turnover_reduction=b.mean_turnover-a.mean_turnover)
            if annual:row['cumulative_delta']=a.cumulative-b.cumulative
            for field in CORE+(('cumulative',) if annual else ()):
                row[field+'_candidate'],row[field+'_control']=a[field],b[field]
            details.append(row)
    details=pd.DataFrame(details);summaries=[]
    groups=[*keys,'comparison','candidate_arm','control_arm']
    for key,group in details.groupby(groups,sort=True):
        case=dict(zip(groups,key))
        cohorts={'ensemble':(-1,)} if set(group.member_seed)=={-1} else {'all5':SEEDS,'new4':SEEDS[1:]}
        for cohort,seeds in cohorts.items():
            selected=group.loc[group.member_seed.isin(seeds)]
            assert len(selected)==len(seeds) and set(selected.member_seed)==set(seeds)
            row=dict(**case,cohort=cohort,seed_count=len(seeds))
            for field in DELTA+(('cumulative_delta',) if annual else ()):
                values=selected[field]
                row.update({field+'_mean':values.mean(),field+'_std':values.std(ddof=1),field+'_median':values.median(),
                    field+'_min':values.min(),field+'_max':values.max(),field+'_positive_count':int(values.gt(0).sum()),
                    field+'_tie_count':int(values.eq(0).sum())})
            summaries.append(row)
    return details,pd.DataFrame(summaries)


def block_comparisons(weekly,reference=False):
    rows=[]
    for key,group in weekly.loc[weekly.phase.eq('test')].groupby(BASE,sort=True):
        case=dict(zip(BASE,key));indexed=group.set_index(['arm','seed','date']).sort_index()
        for name,aa,sa,bb,sb,member in pair_specs(reference):
            a,b=indexed.loc[(aa,sa)].sort_index(),indexed.loc[(bb,sb)].sort_index()
            pd.testing.assert_index_equal(a.index,b.index)
            rows.append(dict(**case,comparison=name,candidate_arm=aa,candidate_seed=sa,control_arm=bb,
                control_seed=sb,member_seed=member,**paired(a.net.to_numpy(),b.net.to_numpy())))
        for family in FAMILIES:
            for cohort,seeds in {'all5':SEEDS,'new4':SEEDS[1:]}.items():
                members=[indexed.loc[(f'{family}_{mode}',seed)].sort_index() for mode in ('linear','direct') for seed in seeds]
                for member in members[1:]:pd.testing.assert_index_equal(members[0].index,member.index)
                n=len(seeds)
                rows.append(dict(**case,comparison='single_weekly_mean',candidate_arm=f'{family}_linear',candidate_seed=-2,
                    control_arm=f'{family}_direct',control_seed=-2,member_seed=-2,cohort=cohort,
                    **paired(np.mean([f.net.to_numpy() for f in members[:n]],axis=0),
                             np.mean([f.net.to_numpy() for f in members[n:]],axis=0))))
    return pd.DataFrame(rows)


def check_direct_reference(weekly,path):
    if not path.exists():return False
    reference=pd.read_parquet(path);reference.date=pd.to_datetime(reference.date)
    keys=[*BASE,'arm','seed','date']
    direct=weekly.loc[weekly.arm.str.endswith('_direct')].sort_values(keys).reset_index(drop=True)
    reference=reference.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(direct[keys],reference[keys])
    for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
        np.testing.assert_array_equal(direct[column],reference[column])
    return True


def publish(out=OUT):
    out,report=Path(out),Path(out)/'report'
    weekly_path=report/'weekly.parquet'
    weekly=validate(pd.read_parquet(weekly_path))
    direct_reference=report/'direct_reference.parquet'
    direct_checked=check_direct_reference(weekly,direct_reference)
    metrics,years=calculate(weekly)
    assert len(metrics)==432 and len(years)==1944
    stability=aggregate_stats(metrics.loc[~metrics.ensemble],[*BASE,'arm'],CORE)
    annual_stability=aggregate_stats(years.loc[~years.ensemble],[*BASE,'arm','year'],('cumulative',*CORE))
    compared_weekly,compared_metrics,compared_years=weekly,metrics,years
    tables=dict(metrics=metrics,yearly=years,stability=stability,yearly_stability=annual_stability)
    has_reference=B0_REFERENCE.exists()
    if has_reference:
        reference=validate(pd.read_parquet(B0_REFERENCE),reference=True)
        ref_metrics,ref_years=calculate(reference)
        compared_weekly=pd.concat([weekly,reference],ignore_index=True)
        compared_metrics=pd.concat([metrics,ref_metrics],ignore_index=True)
        compared_years=pd.concat([years,ref_years],ignore_index=True)
        tables.update(B0_reference_metrics=ref_metrics,B0_reference_yearly=ref_years)
    details,summary=comparisons(compared_metrics,reference=has_reference)
    yearly_details,yearly_summary=comparisons(compared_years,annual=True,reference=has_reference)
    blocks=block_comparisons(compared_weekly,has_reference)
    tables.update(comparisons=details,comparison_summary=summary,yearly_comparisons=yearly_details,
        yearly_comparison_summary=yearly_summary,paired=blocks)
    for name,frame in tables.items():frame.to_csv(report/(name+'.csv'),index=False)
    metadata=[out/name for name in ('input_manifest.json','rule_lock.json','all_validation_locked.json','specs.json','oof_manifest.json')]
    for path in metadata:
        assert path.is_file(),path
        json.loads(path.read_text(encoding='utf8'))
    provenance=[Path(__file__),ROOT/'scripts/report_linear_seed_ensemble.py',ROOT/'scripts/report_rolling_anchor_seeds.py',
        weekly_path,*metadata]
    provenance += [p for p in out.rglob('*') if p.is_file() and p.parent!=report and
        (p.suffix=='.pt' or ('lock' in p.name and p.suffix=='.json') or p.name.endswith('ranks.parquet'))]
    if has_reference:provenance.append(B0_REFERENCE)
    if direct_checked:provenance.append(direct_reference)
    hashes={str(p):sha(p) for p in sorted(set(provenance))+[report/(name+'.csv') for name in tables]}
    focus='phase=="test" and book=="LS50" and trade_bps==10'
    stress='phase=="test" and book=="LS50" and trade_bps==30'
    findings=[]
    for row in summary.query(focus+' and comparison=="linear_vs_direct"').itertuples():
        findings.append(f'{row.candidate_arm} 对 {row.control_arm}，{row.cohort}：年化较高{row.cagr_delta_positive_count}/{row.seed_count}、'
            f'Sharpe较高{row.sharpe_delta_positive_count}/{row.seed_count}、回撤较低{row.mdd_improvement_positive_count}/{row.seed_count}；'
            f'平均年化差{100*row.cagr_delta_mean:+.2f}、MDD改善{100*row.mdd_improvement_mean:+.2f}个百分点。')
    for row in summary.query(focus+' and comparison=="ensemble_linear_vs_direct"').itertuples():
        findings.append(f'{row.candidate_arm}集成相对直接集成：年化差{100*row.cagr_delta_mean:+.2f}、'
            f'MDD改善{100*row.mdd_improvement_mean:+.2f}个百分点，Sharpe差{row.sharpe_delta_mean:+.3f}。')
    for row in summary.query(focus+' and comparison=="ensemble_vs_members" and cohort=="all5"').itertuples():
        findings.append(f'{row.candidate_arm}集成回撤低于自身{row.mdd_improvement_positive_count}/5成员。')
    reference_text=(display(tables['B0_reference_metrics'].query(focus+' and ensemble').sort_values('arm'))
        if has_reference else '旧B0周账本在本机不可用，本页不提供该跨家族参考。')
    doc=ROOT/'docs/research_20261120_pseries_linear_seeds_results.md'
    text=[
        '# P系列原特征线性精排：五seed及等权排名集成',
        '2026-11-20 Asia/Shanghai。complete。[冻结协议](research_20261120_pseries_linear_seeds_protocol.md)。',
        '## 结论',*findings,
        'all5为seed42–46，new4为43–46。不同初始化共享同一已读市场路径；改善个数和区间不能当五份独立市场证据。'
        '所有预注册家族、seed及费用保留，未按历史选成员或改权重。',
        '## 输入、训练与样本外边界',
        '三家族为原P4、原P6及P4＋Muon＋Squared ReLU；每家族五seed，分别比较直接排序和旧式原特征线性精排。'
        '精排输入是原30特征加方向统一后的主干分数、候选秩/N和入选边界分差，共33维；不读取128维隐藏向量。'
        '后层128维精排属于另一个B0批次，本页不将其结果混入。',
        '主干按各自已锁多空三轮窗口融合原单位mu，再对完整已知截面做zscore以统一有界残差单位；'
        '直接排序的单调变换不应改变实际交易名单，需与父原单位mu回放逐周核对。'
        '各家族各seed自己的2010/2014截止、八轮前缀产生2010–2013/2014–2017滚动样本外分数；'
        '标准化只拟合训练候选，不使用最终2018主干回填元训练分数。',
        '保留410输入周、408成熟训练周及完整事前股票日期键，Top100/Bottom50候选优先、候选外原顺序、'
        '.25*tanh修正、原边界/收益差加权pair logistic损失和.01修正平方罚、日期等权统计。'
        'AdamW lr .001、weight_decay .01、每头12轮×408周=4896更新；三家族×五seed×多空共30头、146880更新。'
        '每腿只按153周验证10bp净Sharpe选头，平局早优；全部30头锁定后才生成新增历史精排结果。',
        '五seed分别等权平均完整共同池归一化秩，整数和、symbol平局；先集成长20，再按共同最终多头排除名单'
        '重新构造各成员空侧候选并精排，取集成空10。S10不排多头；不能平均不同排除名单的旧LS50缓存。',
        '训练截止2018-01-01，2018–2020验证153周，2021-01-08至2026-10-23历史297周，最后退出2026-11-02。'
        'L20/S10各满名义预算，LS50各半；主费用10bp＋8.35%年借券，压力30bp＋12%。'
        '逐年收益为累计，MDD从1起算，Sharpe按周sqrt52；换手是连续权重绝对变动周均，2026非全年。',
        '## 主费用：LS50全期',display(metrics.query(focus).sort_values(['ensemble','seed','arm'])),
        '## 跨seed稳定性',stability_display(stability.query(focus)),
        '## 同seed与集成比较',comparison_display(summary.query(focus+' and comparison!="B0_ensemble_reference"')),
        'cross_family_system比较Muon＋Squared ReLU＋线性与原P4＋线性的完整系统，包含主干/优化器/激活差异；'
        '不能把该差额称为线性精排的单因素增量。ensemble_vs_members按每个成员分别比较，非只比成员均值。',
        '## 主费用：逐年四指标',display(years.query(focus).sort_values(['year','ensemble','seed','arm']),annual=True),
        '逐年各seed差、all5/new4改善计数及年度稳定性见yearly_comparisons.csv、yearly_comparison_summary.csv、yearly_stability.csv。',
        '## 压力费用：LS50全期',display(metrics.query(stress).sort_values(['ensemble','seed','arm'])),
        '## 配对不确定性',blocks.query(focus).to_markdown(index=False,floatfmt='.3f'),
        '仅对历史计算同日期8周移动块5000次区间，单位bp/周。single_weekly_mean是成员周收益均值比较，'
        '不是实际重新选股的排名集成。多次历史检验未做多重比较校正，跨零不代表严格等效。',
        '## 旧B0参考',reference_text,
        'B0来自原已验收周账本，单独计算、不计入本批97200行主表。跨主干比较是系统参考，不能替代各家族自身直接对照。',
        '## 验收与复现',
        '97200周、432全期和1944年度指标覆盖全部预注册路径，日期/费用分解及独立CAGR、MDD、Sharpe和换手公式通过。'
        +('提供的父直接排序参考账本已按同键及net/gross/turnover/trading/borrow逐列精确复现。' if direct_checked else
          '本次未提供独立direct_reference.parquet；父直接排序名单/账本复现须以主运行器审计为准，本报告未另行证明。')
        +'源码、OOF前缀、预算、选轮及空侧排除接线以input_manifest、oof_manifest、各头状态和原运行器验收为准；指标重算不能替代来源核验。',
        '`python scripts/report_pseries_linear_seeds.py --out outputs/pseries_linear_seeds_v1`；`--self-check`核合成指标、'
        '同seed配对、all5/new4与实际集成分组、年度差及区间方向。三组合两费档完整结果见report CSV。',
        '## 证据与限制',
        *[f'- `{p}`：`{h}`' for p,h in hashes.items() if Path(p).name in ('input_manifest.json','weekly.parquet','metrics.csv','all_validation_locked.json','oof_manifest.json')],
        '已读历史探索性复检；固定幸存池、回溯行业/复权、资格不等于真实券源、缺失及受阻退出代理等父限制继承。'
        '未验证未读市场或真实成交，原始输出仅本机，未部署、未扩大seed或调参预算。']
    doc.write_text('\n\n'.join(text)+'\n',encoding='utf8')
    write_json(report/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics_rows=len(metrics),yearly_rows=len(years),
        independent_metrics_audit='pass',families=list(FAMILIES),seeds=list(SEEDS),direct_reference_checked=direct_checked,
        evidence_sha256=hashes,results_sha256=sha(doc),source_sha256=sha(Path(__file__))))
    print('complete: three financial families, paired linear heads and executable five-seed rank ensembles',flush=True)


def self_check():
    dates=pd.date_range('2021-01-08',periods=297,freq='W-FRI')
    base=pd.DataFrame(dict(date=dates,net=np.resize([.02,-.03,.01,.005],len(dates)),turnover=np.linspace(.5,1,len(dates)),
        entry_at=dates+pd.Timedelta(days=3),exit_at=dates+pd.Timedelta(days=10)))
    case=dict(phase='test',book='LS50',trade_bps=10,borrow_annual=.0835)
    pieces=[]
    for arm in ARMS:
        for seed in (-1,*SEEDS):
            extra=(.0003 if seed==-1 else .0001) if arm.endswith('_linear') else 0.
            pieces.append(base.assign(**case,arm=arm,seed=seed,ensemble=seed==-1,net=base.net+extra,
                turnover=base.turnover-(.1 if arm.endswith('_linear') else 0)))
    weekly=pd.concat(pieces,ignore_index=True)
    metrics,years=calculate(weekly)
    assert len(metrics)==36 and len(years)==216
    stability=aggregate_stats(metrics.loc[~metrics.ensemble],[*BASE,'arm'],CORE)
    assert len(stability)==12 and set(stability.seed_count)=={4,5}
    details,summary=comparisons(metrics)
    assert len(details)==54
    for cohort,count in (('all5',5),('new4',4)):
        selected=summary.loc[summary.comparison.eq('linear_vs_direct')&summary.cohort.eq(cohort)]
        assert len(selected)==3 and selected.cagr_delta_positive_count.eq(count).all()
        assert selected.turnover_reduction_positive_count.eq(count).all()
        selected=summary.loc[summary.comparison.eq('ensemble_vs_members')&summary.candidate_arm.str.endswith('_linear')&summary.cohort.eq(cohort)]
        assert len(selected)==3 and selected.cagr_delta_positive_count.eq(count).all()
    annual,_=comparisons(years,annual=True)
    assert len(annual)==54*6 and 'cumulative_delta' in annual
    blocks=block_comparisons(weekly)
    assert len(blocks)==60
    np.testing.assert_allclose(blocks.loc[blocks.comparison.eq('single_weekly_mean'),'mean_delta_bps'],1.,atol=1e-10)
    assert blocks.phase.eq('test').all()
    print('self-check passed: independent metrics, family pairs, all5/new4, ensemble/member counts, annual deltas, historical block direction',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    self_check() if args.self_check else publish(args.out)
