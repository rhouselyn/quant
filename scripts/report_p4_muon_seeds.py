"""Replay paired P4 replicas and equal-weight full-pool rank ensembles."""
import argparse
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'outputs/optimizer_activation_v1/frozen_source'
sys.path.insert(0, str(SRC/'src'))

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from quant_mvp.financial_scoring import fuse_probability_epochs
from evaluate_dataset_three_year import phase_proxy, snapshot, score_pair, run_book
from eval_weekly_architecture import pick_targets
from run_p4_muon_seeds import (OUT, OLD, STANDARD, TAPE, SEEDS, ARMS, discovery,
                               read, sha, write, verify_scores, verify)

_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from report_rolling_anchor_seeds import checked_stats, aggregate_stats, paired
if _visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visibility

BOOKS = {'L20':(20,0,1.,0.), 'S10':(0,10,0.,1.), 'LS50':(20,10,.5,.5)}
FEES = ((10,.0835),(30,.12))
KEYS = ['phase','book','trade_bps','borrow_annual']
CORE = ('cagr','max_drawdown','sharpe','mean_turnover')
RESULT = ROOT / 'docs/research_20261119_p4_muon_seeds_results.md'


def source(spec, phase, base, schedule):
    verify_scores(spec, phase)
    path = spec['validation_scores' if phase == 'validation' else 'test_scores']
    frame = pd.read_parquet(path)
    frame.date = pd.to_datetime(frame.date)
    lock = read(spec['lock'])
    # P4 retains raw-unit epoch fusion; cross-sectional zscore would change the experiment.
    legs = [fuse_probability_epochs(frame,lock[side+'_epochs']) for side in ('long','short')]
    return score_pair(base, *legs, schedule)


def order(rows, side, exclude=()):
    known = rows.loc[np.isfinite(rows.score_long) & np.isfinite(rows.score_short)]
    if side == 'short':
        liquid = known.loc[np.isfinite(known.amount) & known.amount.gt(0)]
        known = liquid.loc[liquid.amount.rank(pct=True).gt(.6) & liquid.short_ok & ~liquid.symbol.isin(exclude)]
    return known.sort_values(['score_'+side,'symbol'],ascending=[side=='short',True])


def rank_mean(orders):
    assert len(orders) == 5
    names = pd.Index(sorted(orders[0].symbol))
    assert names.is_unique
    sums = pd.Series(0,index=names,dtype='int64')
    for member in orders:
        assert member.symbol.is_unique and set(member.symbol) == set(names)
        sums += pd.Series(np.arange(len(names),dtype=np.int64),index=member.symbol).reindex(names)
    return sums.rename('rank_sum').rename_axis('symbol').reset_index().sort_values(['rank_sum','symbol'])


def ensemble_rows(rows, book):
    first = rows[0]
    for other in rows[1:]:
        for column in ('symbol','amount','short_ok'):
            pd.testing.assert_series_equal(first[column].reset_index(drop=True),other[column].reset_index(drop=True))
        np.testing.assert_array_equal(np.isfinite(first.score_long),np.isfinite(other.score_long))
        np.testing.assert_array_equal(np.isfinite(first.score_short),np.isfinite(other.score_short))
    long = rank_mean([order(row,'long') for row in rows])
    exclude = tuple(long.symbol.head(BOOKS[book][0]))
    short = rank_mean([order(row,'short',exclude) for row in rows])
    result = first.copy()
    known = np.isfinite(first.score_long) & np.isfinite(first.score_short)
    for side, selected in (('long',long),('short',short)):
        outsiders = first.loc[known & ~first.symbol.isin(selected.symbol)].sort_values('symbol')
        names = list(selected.symbol) + list(outsiders.symbol)
        encoding = pd.Series(np.arange(len(names),dtype=float),index=names)
        result['score_'+side] = result.symbol.map(encoding)*(1 if side=='short' else -1)
    selected = pick_targets(result,*BOOKS[book])
    assert {s for sign,s in selected if sign==1} == set(long.symbol.head(BOOKS[book][0]))
    assert {s for sign,s in selected if sign==-1} == set(short.symbol.head(BOOKS[book][1]))
    return result, pd.concat([long.assign(side='long'),short.assign(side='short')],ignore_index=True)


def replay(specs, only42=False):
    weeks = []
    for phase in ('validation','test'):
        directory = STANDARD / ('validation' if phase=='validation' else 'history')
        base,schedule,_ = phase_proxy(directory,snapshot(directory),TAPE,TAPE.with_name('eligibility.parquet'),phase=phase)
        assert len(schedule) == (153 if phase=='validation' else 297)
        for arm in ARMS:
            members = sorted([s for s in specs if s['arm']==arm],key=lambda s:s['seed'])
            assert [s['seed'] for s in members] == ([42] if only42 else list(SEEDS))
            sources = [source(spec,phase,base,schedule) for spec in members]
            for spec,frame in zip(members,sources):
                for book, budget in BOOKS.items():
                    for fee,borrow in FEES:
                        week = run_book(frame,schedule,budget,fee,borrow)[0]
                        weeks.append(week.assign(phase=phase,arm=arm,seed=spec['seed'],ensemble=False,
                            book=book,trade_bps=fee,borrow_annual=borrow))
            if not only42:
                groups = [dict(tuple(frame.groupby('date',sort=True))) for frame in sources]
                for book,budget in BOOKS.items():
                    pieces,ranks = [],[]
                    for day in schedule.date:
                        frame,rank = ensemble_rows([group[day] for group in groups],book)
                        pieces.append(frame)
                        ranks.append(rank.assign(date=day,book=book,arm=arm,phase=phase))
                    path = OUT/'orders'/arm/phase
                    path.mkdir(parents=True,exist_ok=True)
                    pd.concat(ranks,ignore_index=True).to_parquet(path/f'{book}_ranks.parquet',index=False)
                    fused = pd.concat(pieces,ignore_index=True)
                    fused.to_parquet(path/f'{book}.parquet',index=False)
                    for fee,borrow in FEES:
                        week = run_book(fused,schedule,budget,fee,borrow)[0]
                        weeks.append(week.assign(phase=phase,arm=arm,seed=-1,ensemble=True,
                            book=book,trade_bps=fee,borrow_annual=borrow))
            print('replayed',phase,arm,'seed42 check' if only42 else 'five seeds and ensemble',flush=True)
    weekly = pd.concat(weeks,ignore_index=True)
    assert len(weekly) == (5400 if only42 else 32400)
    assert not weekly.duplicated([*KEYS,'arm','seed','date']).any()
    np.testing.assert_allclose(weekly.net,weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost,rtol=0,atol=1e-12)
    return weekly


def calculate(weekly):
    metrics,years = [],[]
    for key,week in weekly.groupby([*KEYS,'arm','seed','ensemble'],sort=True):
        case = dict(zip([*KEYS,'arm','seed','ensemble'],key))
        assert len(week) == (153 if case['phase']=='validation' else 297)
        metrics.append(dict(**case,**checked_stats(week)))
        for year,part in week.groupby(week.date.dt.year):
            years.append(dict(**case,year=int(year),partial_year=year==2026,**checked_stats(part)))
    return pd.DataFrame(metrics),pd.DataFrame(years)


def check_discovery(metrics):
    old = pd.read_csv(OLD/'recovery_v1/comparison/metrics.csv')
    selected = metrics.loc[metrics.seed.eq(42)]
    assert len(selected) == 24
    for row in selected.itertuples():
        ref = old.loc[(old.phase==row.phase)&(old.book==row.book)&(old.arm==row.arm)
                      &(old.trade_bps==row.trade_bps)&(old.borrow_annual==row.borrow_annual)]
        ref = ref.drop_duplicates(subset=list(CORE))
        assert len(ref)==1,(row.arm,row.phase,row.book)
        for field in CORE:
            np.testing.assert_allclose(getattr(row,field),ref[field].iloc[0],rtol=1e-10,atol=1e-12,err_msg=str(row))


def comparisons(weekly,metrics,annual=False):
    keys = KEYS + (['year'] if annual else [])
    details = []
    table = metrics.set_index([*keys,'arm','seed'])
    for case,part in metrics.groupby(keys,sort=True):
        values = dict(zip(keys,case))
        for seed in SEEDS+(-1,):
            a,b = (table.loc[(*case,arm,seed)] for arm in ARMS[::-1])
            delta = dict(cagr_delta=a.cagr-b.cagr,mdd_improvement=b.max_drawdown-a.max_drawdown,
                         sharpe_delta=a.sharpe-b.sharpe,turnover_reduction=b.mean_turnover-a.mean_turnover)
            if annual:
                delta['cumulative_delta'] = a.cumulative-b.cumulative
            details.append(dict(**values,seed=seed,**delta))
    return pd.DataFrame(details)


def uncertainty(weekly):
    results = []
    for case,part in weekly.loc[weekly.phase.eq('test')].groupby(KEYS,sort=True):
        common = dict(zip(KEYS,case))
        values = part.pivot(index='date',columns=['arm','seed'],values='net').sort_index()
        assert values.notna().all().all()
        for seed in SEEDS+(-1,):
            results.append(dict(**common,comparison='candidate_vs_P4',seed=seed,
                **paired(values[ARMS[1],seed].to_numpy(),values['P4',seed].to_numpy())))
        for cohort,seeds in (('all5',SEEDS),('new4',SEEDS[1:])):
            results.append(dict(**common,comparison=cohort+'_weekly_mean',seed=-2,
                **paired(values[ARMS[1]][list(seeds)].mean(axis=1).to_numpy(),values['P4'][list(seeds)].mean(axis=1).to_numpy())))
    return pd.DataFrame(results)


def display(frame,annual=False):
    fields = (['year'] if annual else [])+['arm','seed','cumulative' if annual else 'cagr','max_drawdown','sharpe','mean_turnover']
    shown = frame[fields].copy()
    shown.seed = shown.seed.map(lambda x:'等权排名集成' if x==-1 else str(x))
    for key in ('cagr','cumulative','max_drawdown','mean_turnover'):
        if key in shown:
            shown[key] = shown[key].map(lambda v:f'{100*v:.2f}%')
    shown.sharpe = shown.sharpe.map(lambda v:f'{v:.3f}')
    return shown.to_markdown(index=False)


def publish():
    manifest = read(OUT/'input_manifest.json')
    verify(manifest)
    specs = read(OUT/'specs.json')
    assert len(specs)==10 and {(s['arm'],s['seed']) for s in specs} == {(a,s) for a in ARMS for s in SEEDS}
    assert read(OUT/'validation_locks.json') == {f"{s['seed']}/{s['arm']}":sha(s['lock']) for s in specs}
    weekly = replay(specs)
    metrics,years = calculate(weekly)
    check_discovery(metrics)
    stability = aggregate_stats(metrics.loc[~metrics.ensemble],[*KEYS,'arm'],CORE)
    yearly_stability = aggregate_stats(years.loc[~years.ensemble],[*KEYS,'arm','year'],('cumulative',*CORE))
    matched = comparisons(weekly,metrics)
    yearly_matched = comparisons(weekly,years,True)
    stability_rows = []
    for cohort,seeds in (('all5',SEEDS),('new4',SEEDS[1:])):
        for case,part in matched.loc[matched.seed.isin(seeds)].groupby(KEYS):
            row = dict(zip(KEYS,case),cohort=cohort,seed_count=len(seeds))
            for col in ('cagr_delta','mdd_improvement','sharpe_delta','turnover_reduction'):
                row.update({col+'_mean':part[col].mean(),col+'_positive_count':int(part[col].gt(0).sum())})
            stability_rows.append(row)
    paired_table = uncertainty(weekly)
    ensemble_comparisons = []
    for key,part in metrics.groupby([*KEYS,'arm'],sort=True):
        ensemble = part.loc[part.ensemble].iloc[0]
        for member in part.loc[~part.ensemble].itertuples():
            ensemble_comparisons.append(dict(zip([*KEYS,'arm'],key),seed=member.seed,
                cagr_delta=ensemble.cagr-member.cagr,mdd_improvement=member.max_drawdown-ensemble.max_drawdown,
                sharpe_delta=ensemble.sharpe-member.sharpe,turnover_reduction=member.mean_turnover-ensemble.mean_turnover))
    report = OUT/'report'
    report.mkdir(exist_ok=True)
    weekly.to_parquet(report/'weekly.parquet',index=False)
    outputs = dict(metrics=metrics,yearly=years,stability=stability,yearly_stability=yearly_stability,
        comparisons=matched,yearly_comparisons=yearly_matched,paired_stability=pd.DataFrame(stability_rows),
        paired=paired_table,ensemble_vs_members=pd.DataFrame(ensemble_comparisons))
    for name,frame in outputs.items():
        frame.to_csv(report/f'{name}.csv',index=False)
    focus = 'phase=="test" and book=="LS50" and trade_bps==10'
    counts = pd.DataFrame(stability_rows).query(focus)
    lines = [f"{r.cohort}：候选同seed回撤较低{r.mdd_improvement_positive_count}/{r.seed_count}，"
             f"年化较高{r.cagr_delta_positive_count}/{r.seed_count}，Sharpe较高{r.sharpe_delta_positive_count}/{r.seed_count}。"
             for r in counts.itertuples()]
    text = '\n\n'.join([
        '# P4与Muon＋Squared ReLU五seed和排名集成结果',
        '2026-11-19 Asia/Shanghai。complete。[冻结协议](research_20261119_p4_muon_seeds_protocol.md)。',
        '## 低回撤复现核对', '\n'.join(lines),
        'seed42是发现样本，new4为新增配对种子；均共享已反复读取的历史市场。以下全部预注册路径保留，未按历史删seed或改预算。',
        '## 主费用LS50全期', display(metrics.query(focus).sort_values(['seed','arm'])),
        '## 主费用LS50逐年', display(years.query(focus).sort_values(['year','seed','arm']),True),
        '## 跨seed稳定性', stability.query(focus).to_markdown(index=False),
        '## 30bp与12%借券压力',display(metrics.query('phase=="test" and book=="LS50" and trade_bps==30').sort_values(['seed','arm'])),
        '## 验收及复现',
        '两臂各五seed八轮，十锁先于新增历史评分。P4原单位三轮mu融合，再做完整共同池整数平均秩；LS50空侧按各自最终集成长20重新排除。'
        '两个seed42全期四指标逐案匹配原报告，32400周账本/144全期/648年度指标，所有指标由原账本及独立公式交叉核对。'
        '逐年稳定性、同seed改善、集成对各成员、8周移动块5000次区间见report CSV。年内回撤以1起，跨年换手连续，2026仅部分年度。',
        '`python scripts/report_p4_muon_seeds.py`；协议、输入源码hash、模型及锁来源在 outputs/p4_muon_seeds_v1/input_manifest.json、specs.json及validation_locks.json。',
        '## 限制',
        '本批未验证未读新市场或真实成交；固定幸存池、回溯行业/复权、代理成交和估值、资格不等于真实券源等父限制继承。'
        '候选由历史选出，多seed不能消除选择偏差；未做多重比较校正。原始输出和权重仅本机，未部署或扩大试验集合。'])+'\n'
    RESULT.write_text(text,encoding='utf8')
    evidence = [OUT/'input_manifest.json',OUT/'rule_lock.json',OUT/'specs.json',OUT/'validation_locks.json',RESULT,
                report/'weekly.parquet',*[report/f'{name}.csv' for name in outputs]]
    evidence += list((OUT/'orders').rglob('*.parquet'))
    for spec in specs:
        evidence += [Path(spec[k]) for k in ('validation_scores','test_scores','lock')]
        evidence += [Path(spec['run'])/'config.yaml']
        if (Path(spec['run'])/'training_state.pt').exists():
            evidence.append(Path(spec['run'])/'training_state.pt')
    verify(manifest)
    write(report/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics=len(metrics),yearly=len(years),
                                     evidence={str(path):sha(path) for path in evidence}))


def self_check():
    rng = np.random.default_rng(42)
    rows = [pd.DataFrame(dict(symbol=[f's{i:03}' for i in range(200)],amount=np.arange(1,201),
        short_ok=True,score_long=rng.normal(size=200),score_short=rng.normal(size=200))) for _ in SEEDS]
    for book in BOOKS:
        frame,ranks = ensemble_rows(rows,book)
        other,_ = ensemble_rows(list(reversed(rows)),book)
        pd.testing.assert_frame_equal(frame,other)
        names = pick_targets(frame,*BOOKS[book])
        assert not {s for side,s in names if side==1}&{s for side,s in names if side==-1}
    empty = rows[0].iloc[:0]
    assert rank_mean([empty]*5).empty
    singleton = rank_mean([rows[0].head(1)]*5)
    assert singleton.rank_sum.iloc[0]==0
    try:
        rank_mean([rows[0].head(1),*([rows[0].head(2)]*4)])
    except AssertionError:
        pass
    else:
        raise AssertionError('inconsistent rank pools accepted')
    print('self-check passed: common pools, short exclusion, rank permutation/ties, singleton/empty',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--seed42-check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.self_check:
            self_check()
        elif args.seed42_check:
            specs=[dict(record,seed=42,arm=arm) for arm,record in discovery().items()]
            weekly=replay(specs,only42=True)
            metrics,_=calculate(weekly)
            check_discovery(metrics)
            write(OUT/'seed42_check.json',dict(status='pass',weekly_rows=len(weekly),metrics=len(metrics),
                script_sha256=sha(Path(__file__))))
        else:
            publish()
