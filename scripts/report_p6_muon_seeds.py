"""P6 optimizer paired seeds and executable equal-weight rank ensembles."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import report_p4_muon_seeds as r
import run_p6_muon_seeds as worker

ROOT,OUT,ARMS,SEEDS=worker.ROOT,worker.OUT,worker.ARMS,worker.SEEDS
RESULT=ROOT/'docs/research_20261120_p6_muon_seeds_results.md'


def bind():
    worker.bind()
    r.OUT,r.ARMS,r.RESULT=OUT,ARMS,RESULT


def baseline_replay():
    spec=worker.original();weeks=[]
    for phase in ('validation','test'):
        directory=r.STANDARD/('validation' if phase=='validation' else 'history')
        base,schedule,_=r.phase_proxy(directory,r.snapshot(directory),r.TAPE,r.TAPE.with_name('eligibility.parquet'),phase=phase)
        frame=r.source(spec,phase,base,schedule)
        for book,budget in r.BOOKS.items():
            for fee,borrow in r.FEES:
                week=r.run_book(frame,schedule,budget,fee,borrow)[0]
                weeks.append(week.assign(phase=phase,arm='P6',seed=42,ensemble=False,book=book,
                    trade_bps=fee,borrow_annual=borrow))
    weekly=pd.concat(weeks,ignore_index=True)
    assert len(weekly)==2700
    return weekly


def check_original(metrics,weekly):
    old=pd.read_csv(ROOT/'outputs/group_fox_v1/report/metrics.csv')
    selected=metrics.loc[metrics.seed.eq(42)&metrics.arm.eq('P6')]
    assert len(selected)==12
    for row in selected.itertuples():
        ref=old.loc[(old.phase==row.phase)&(old.book==row.book)&(old.arm=='P6')&(old.seed==42)
            &~old.ensemble&(old.trade_bps==row.trade_bps)&(old.borrow_annual==row.borrow_annual)
            &(old.missing_penalty==0)&(old.coverage_scope=='full_calendar')]
        assert len(ref)==1,(row.phase,row.book,row.trade_bps)
        for field in r.CORE:
            np.testing.assert_allclose(getattr(row,field),ref[field].iloc[0],rtol=1e-10,atol=1e-12,err_msg=str(row))
    old_week=pd.read_parquet(ROOT/'outputs/group_fox_v1/report/weekly.parquet')
    old_week.date=pd.to_datetime(old_week.date)
    selected=weekly.loc[weekly.arm.eq('P6')&weekly.seed.eq(42)]
    for case,frame in selected.groupby(r.KEYS,sort=True):
        values=dict(zip(r.KEYS,case))
        ref=old_week.loc[old_week.portfolio.eq(Path(worker.original()['run']).name)
            &(old_week.missing_penalty==0)&(old_week.coverage_scope=='full_calendar')]
        for field,value in values.items():
            ref=ref.loc[ref[field].eq(value)]
        frame,ref=(f.sort_values('date') for f in (frame,ref))
        np.testing.assert_array_equal(frame.date,ref.date)
        for field in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
            np.testing.assert_allclose(frame[field],ref[field],rtol=0,atol=1e-12,err_msg=str(values))


def uncertainty(weekly):
    rows=[]
    for case,part in weekly.loc[weekly.phase.eq('test')].groupby(r.KEYS,sort=True):
        common=dict(zip(r.KEYS,case))
        values=part.pivot(index='date',columns=['arm','seed'],values='net').sort_index()
        assert values.notna().all().all()
        for seed in SEEDS+(-1,):
            rows.append(dict(**common,comparison='candidate_vs_P6',seed=seed,
                **r.paired(values[ARMS[1],seed].to_numpy(),values[ARMS[0],seed].to_numpy())))
        for cohort,seeds in (('all5',SEEDS),('new4',SEEDS[1:])):
            rows.append(dict(**common,comparison=cohort+'_weekly_mean',seed=-2,
                **r.paired(values[ARMS[1]][list(seeds)].mean(axis=1).to_numpy(),
                           values[ARMS[0]][list(seeds)].mean(axis=1).to_numpy())))
    return pd.DataFrame(rows)


def publish():
    bind();manifest=r.read(OUT/'input_manifest.json');r.verify(manifest)
    specs=r.read(OUT/'specs.json')
    assert len(specs)==10 and {(s['arm'],s['seed']) for s in specs}=={(a,s) for a in ARMS for s in SEEDS}
    assert r.read(OUT/'validation_locks.json')=={f"{s['seed']}/{s['arm']}":r.sha(s['lock']) for s in specs}
    weekly=r.replay(specs);metrics,years=r.calculate(weekly)
    assert (len(weekly),len(metrics),len(years))==(32400,144,648)
    check_original(metrics,weekly)
    stability=r.aggregate_stats(metrics.loc[~metrics.ensemble],[*r.KEYS,'arm'],r.CORE)
    annual_stability=r.aggregate_stats(years.loc[~years.ensemble],[*r.KEYS,'arm','year'],('cumulative',*r.CORE))
    matched=r.comparisons(weekly,metrics);annual=r.comparisons(weekly,years,True)
    summaries=[]
    for cohort,seeds in (('all5',SEEDS),('new4',SEEDS[1:])):
        for case,part in matched.loc[matched.seed.isin(seeds)].groupby(r.KEYS,sort=True):
            row=dict(zip(r.KEYS,case),cohort=cohort,seed_count=len(seeds))
            for column in ('cagr_delta','mdd_improvement','sharpe_delta','turnover_reduction'):
                row.update({column+'_mean':part[column].mean(),column+'_std':part[column].std(ddof=1),
                    column+'_min':part[column].min(),column+'_max':part[column].max(),
                    column+'_positive_count':int(part[column].gt(0).sum())})
            summaries.append(row)
    members=[]
    for key,part in metrics.groupby([*r.KEYS,'arm'],sort=True):
        ensemble=part.loc[part.ensemble].iloc[0]
        for member in part.loc[~part.ensemble].itertuples():
            members.append(dict(zip([*r.KEYS,'arm'],key),seed=member.seed,
                cagr_delta=ensemble.cagr-member.cagr,mdd_improvement=member.max_drawdown-ensemble.max_drawdown,
                sharpe_delta=ensemble.sharpe-member.sharpe,turnover_reduction=member.mean_turnover-ensemble.mean_turnover))
    report=OUT/'report';report.mkdir(exist_ok=True)
    weekly.to_parquet(report/'weekly.parquet',index=False)
    tables=dict(metrics=metrics,yearly=years,stability=stability,yearly_stability=annual_stability,
        comparisons=matched,yearly_comparisons=annual,paired_stability=pd.DataFrame(summaries),
        paired=uncertainty(weekly),ensemble_vs_members=pd.DataFrame(members))
    for name,table in tables.items():table.to_csv(report/f'{name}.csv',index=False)
    focus='phase=="test" and book=="LS50" and trade_bps==10'
    lines=[f'{row.cohort}：候选对原P6同seed，年化较高{row.cagr_delta_positive_count}/{row.seed_count}、'
        f'Sharpe较高{row.sharpe_delta_positive_count}/{row.seed_count}、回撤较低{row.mdd_improvement_positive_count}/{row.seed_count}；'
        f'平均年化差{row.cagr_delta_mean*100:+.2f}、MDD改善{row.mdd_improvement_mean*100:+.2f}个百分点。'
        for row in tables['paired_stability'].query(focus).itertuples()]
    text=['# P6与Muon＋Squared ReLU五seed及等权排名集成',
        '2026-11-20 Asia/Shanghai。complete。[冻结协议](research_20261120_p6_muon_seeds_protocol.md)。',
        '## 结论',*lines,
        '候选seed42本批新训，但原seed42及同段历史已读；new4仍单列43–46。不同seed共用市场路径，不是五份独立市场证据。',
        '## 方法与预算',
        '原P6 faithful_mean_nll、normal_log、within_group_pair_weight=.1保留。候选仅切换Muon隐藏矩阵更新与时间FFN SquaredReLU。'
        '两臂各五seed八轮：原P6 seed42完整模型/评分复用，其余九次新训练；没有追加全池随机pair或延长预算。'
        '原P6与冻结新源码的默认路径经CPU初始参数、概率输出、faithful＋组内pair损失、梯度及AdamW一步逐位一致性核验。',
        'fit_cutoff2018-01-01；2018–2020验证153周，历史2021-01-08至2026-10-23决策297周、最后退出11月2日。'
        '原P6多空各自按验证净Sharpe选单轮、平局早优，平移裁剪相邻三轮；原单位mu均值/概率混合，不截面zscore。'
        '十份验证锁完成后才评分新历史。L20/S10各满预算、LS50各半；主费10bp＋8.35%年借券，压力30bp＋12%。',
        '五seed完整共同池归一化秩等权平均，整数Borda/symbol平局。先取集成长20，各成员空侧按共同最终多头重新排除后排名。'
        'S10不排多头。周均双边换手跨年连续；年度收益为累计，年度MDD从1起，2026非全年。',
        '## 主费用LS50全期',r.display(metrics.query(focus).sort_values(['seed','arm'])),
        '## 逐年四指标',r.display(years.query(focus).sort_values(['year','seed','arm']),True),
        '## 跨seed稳定性',stability.query(focus).to_markdown(index=False),
        'std使用ddof=1，集成不混入seed标准差；all5/new4及每年稳定性详见CSV。',
        '## 集成对自身成员',tables['ensemble_vs_members'].query(focus).to_markdown(index=False),
        '## 费用压力',r.display(metrics.query('phase=="test" and book=="LS50" and trade_bps==30').sort_values(['seed','arm'])),
        '## 配对不确定性',tables['paired'].query(focus).to_markdown(index=False),
        '8周同周移动块5000次，单位bp/周。all5/new4_weekly_mean是成员周收益均值对照，不是实际排名集成。'
        '初始化重复不消除市场样本和多重比较限制，不按历史胜者删成员或改规则。',
        '## 验收与复现',
        '32400周账本、144全期、648年度指标覆盖两臂五seed和各自排名集成；费用分解、日历及独立指标公式交叉检查通过。'
        '原P6 seed42的12组全期四指标及2700周账本逐案核对旧group_fox归档。模型/源码/输入身份与十锁由运行器验证，'
        '指标重算不替代来源和接线核验。',
        '`python scripts/report_p6_muon_seeds.py`；`--baseline-check`只重放原P6 seed42，不读新候选历史。'
        '输入和源码hash见input_manifest.json，选轮见validation_locks.json，原权重/评分来源见specs.json，完成证据见report/complete.json。',
        '## 限制',
        '本批为已读历史探索复检，未验证新未读市场或真实成交；固定幸存池、回溯行业/复权、资格不等于真实券源及代理成交估值限制继承。'
        '权重及原始产物仅本机、未异地备份；未部署或新增超参网格。']
    RESULT.write_text('\n\n'.join(text)+'\n',encoding='utf8')
    paths=[OUT/'input_manifest.json',OUT/'rule_lock.json',OUT/'validation_locks.json',OUT/'specs.json',RESULT,
        report/'weekly.parquet',*[report/f'{name}.csv' for name in tables],*list((OUT/'orders').rglob('*.parquet'))]
    for spec in specs:
        paths += [Path(spec[k]) for k in ('validation_scores','test_scores','lock')]
        paths += [Path(spec['run'])/name for name in ('config.yaml','training_state.pt','preprocessing.json')]
        paths += [Path(spec['run'])/f'epoch_{epoch}.pt' for epoch in range(1,9)]
    r.verify(manifest)
    r.write(report/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics=len(metrics),yearly=len(years),
        evidence={str(path):r.sha(path) for path in sorted(set(paths))}))


def self_check():
    bind();r.self_check()
    dates=pd.date_range('2021-01-08',periods=297,freq='W-FRI')
    base=pd.DataFrame(dict(date=dates,entry_at=dates+pd.Timedelta(days=3),exit_at=dates+pd.Timedelta(days=10),
        net=np.resize([.01,-.02,.005],len(dates)),turnover=.8))
    pieces=[]
    for arm in ARMS:
        for seed in SEEDS+(-1,):
            pieces.append(base.assign(phase='test',book='LS50',trade_bps=10,borrow_annual=.0835,
                arm=arm,seed=seed,ensemble=seed==-1,net=base.net+(.0002 if arm==ARMS[1] else 0)))
    weekly=pd.concat(pieces,ignore_index=True);metrics,years=r.calculate(weekly)
    assert len(metrics)==12 and len(years)==72
    compared=r.comparisons(weekly,metrics)
    assert compared.cagr_delta.gt(0).all() and compared.sharpe_delta.gt(0).all()
    blocks=uncertainty(weekly);assert len(blocks)==8
    np.testing.assert_allclose(blocks.mean_delta_bps,2.,rtol=0,atol=1e-10)
    print('P6 report self-check passed: matching, all5/new4, complete ranks, metrics, paired block direction',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true');parser.add_argument('--baseline-check',action='store_true')
    args=parser.parse_args();bind();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:self_check()
        elif args.baseline_check:
            weekly=baseline_replay();metrics,_=r.calculate(weekly);check_original(metrics,weekly)
            r.write(OUT/'baseline_check.json',dict(status='pass',weekly_rows=len(weekly),metrics=len(metrics),source_sha256=r.sha(Path(__file__))))
            print('original P6 seed42 weekly and metrics replay passed',flush=True)
        else:publish()
