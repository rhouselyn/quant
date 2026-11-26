"""Paired five-seed candidate-pool full-graph judges and executable rank ensembles."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from report_linear_seed_ensemble import calculate, comparison_display, display
from report_rolling_anchor_seeds import ROOT, aggregate_stats, paired, sha, stability_display, write_json

OUT = ROOT/'outputs/anchor_judge_seeds_v1'
PARENT = ROOT/'outputs/anchor_linear_seeds_v1'
SEEDS = (42,43,44,45,46)
CANDIDATE = 'B0_anchor_full'
CONTROLS = ('B0_direct','B0_linear','B0_raw_anchor_linear')
ARMS = (*CONTROLS,CANDIDATE)
BASE = ['phase','book','trade_bps','borrow_annual']
CORE = ('cagr','max_drawdown','sharpe','mean_turnover')
DELTA = ('cagr_delta','sharpe_delta','mdd_improvement','turnover_reduction')
RESULT_REL = 'docs/research_20261120_anchor_judge_seeds_results.md'
PROTOCOL_REL = 'docs/research_20261120_anchor_judge_seeds_protocol.md'
FOCUS = 'phase == "test" and book == "LS50" and trade_bps == 10'


def validate(frame):
    frame=frame.copy();frame.date=pd.to_datetime(frame.date)
    assert len(frame)==64800 and set(frame.arm)==set(ARMS)
    assert frame.ensemble.eq(frame.seed.eq(-1)).all()
    assert not frame.duplicated([*BASE,'arm','seed','date']).any()
    np.testing.assert_allclose(frame.borrow_annual,frame.trade_bps.map({10:.0835,30:.12}),rtol=0,atol=0)
    np.testing.assert_allclose(frame.net,frame.gross_ret-frame.trading_cost-frame.borrow_cost,rtol=0,atol=1e-12)
    cases={(phase,book,fee) for phase in ('validation','test') for book in ('L20','S10','LS50') for fee in (10,30)}
    for arm in ARMS:
        for seed in (-1,*SEEDS):
            member=frame.loc[frame.arm.eq(arm)&frame.seed.eq(seed)]
            assert set(member[['phase','book','trade_bps']].itertuples(index=False,name=None))==cases,(arm,seed)
    return frame


def pair_specs():
    pairs=[]
    for control in CONTROLS:
        pairs += [('candidate_vs_control',CANDIDATE,seed,control,seed,seed) for seed in SEEDS]
        pairs.append(('ensemble_candidate_vs_control',CANDIDATE,-1,control,-1,-1))
    for arm in ARMS:
        pairs += [('ensemble_vs_members',arm,-1,arm,seed,seed) for seed in SEEDS]
    return pairs


def comparisons(metrics,annual=False):
    keys=[*BASE,'year'] if annual else BASE
    rows=[]
    for key,group in metrics.groupby(keys,sort=True):
        case=dict(zip(keys,key));indexed=group.set_index(['arm','seed']).sort_index()
        assert len(indexed)==24 and indexed.index.is_unique
        for name,aa,sa,bb,sb,member in pair_specs():
            a,b=indexed.loc[(aa,sa)],indexed.loc[(bb,sb)]
            row=dict(**case,comparison=name,candidate_arm=aa,candidate_seed=sa,control_arm=bb,
                control_seed=sb,member_seed=member,cagr_delta=a.cagr-b.cagr,sharpe_delta=a.sharpe-b.sharpe,
                mdd_improvement=b.max_drawdown-a.max_drawdown,turnover_reduction=b.mean_turnover-a.mean_turnover)
            if annual:row['cumulative_delta']=a.cumulative-b.cumulative
            rows.append(row)
    details=pd.DataFrame(rows);summaries=[]
    group_keys=[*keys,'comparison','candidate_arm','control_arm']
    for key,part in details.groupby(group_keys,sort=True):
        case=dict(zip(group_keys,key))
        cohorts={'ensemble':(-1,)} if part.member_seed.eq(-1).all() else {'all5':SEEDS,'new4':SEEDS[1:]}
        for cohort,seeds in cohorts.items():
            selected=part.loc[part.member_seed.isin(seeds)]
            assert len(selected)==len(seeds) and set(selected.member_seed)==set(seeds)
            row=dict(**case,cohort=cohort,seed_count=len(seeds))
            for field in DELTA+(('cumulative_delta',) if annual else ()):
                values=selected[field]
                row.update({field+'_mean':values.mean(),field+'_std':values.std(ddof=1),field+'_min':values.min(),
                    field+'_max':values.max(),field+'_positive_count':int(values.gt(0).sum()),field+'_tie_count':int(values.eq(0).sum())})
            summaries.append(row)
    return details,pd.DataFrame(summaries)


def block_comparisons(weekly):
    rows=[]
    for key,group in weekly.loc[weekly.phase.eq('test')].groupby(BASE,sort=True):
        case=dict(zip(BASE,key));indexed=group.set_index(['arm','seed','date']).sort_index()
        for name,aa,sa,bb,sb,member in pair_specs():
            a,b=indexed.loc[(aa,sa)].sort_index(),indexed.loc[(bb,sb)].sort_index()
            pd.testing.assert_index_equal(a.index,b.index)
            rows.append(dict(**case,comparison=name,candidate_arm=aa,candidate_seed=sa,control_arm=bb,
                control_seed=sb,member_seed=member,**paired(a.net.to_numpy(),b.net.to_numpy())))
        for control in CONTROLS:
            for cohort,seeds in {'all5':SEEDS,'new4':SEEDS[1:]}.items():
                members=[indexed.loc[(arm,seed)].sort_index() for arm in (CANDIDATE,control) for seed in seeds]
                for other in members[1:]:pd.testing.assert_index_equal(members[0].index,other.index)
                n=len(seeds)
                rows.append(dict(**case,comparison='single_weekly_mean',candidate_arm=CANDIDATE,candidate_seed=-2,
                    control_arm=control,control_seed=-2,member_seed=-2,cohort=cohort,
                    **paired(np.mean([f.net.to_numpy() for f in members[:n]],axis=0),
                             np.mean([f.net.to_numpy() for f in members[n:]],axis=0))))
    return pd.DataFrame(rows)


def check_reuse(weekly):
    old=pd.read_parquet(PARENT/'report/weekly.parquet');old.date=pd.to_datetime(old.date)
    keys=[*BASE,'arm','seed','date']
    cases=[(weekly.arm.isin(CONTROLS),old.arm.isin(CONTROLS)),
           (weekly.arm.eq(CANDIDATE)&weekly.seed.eq(42),old.arm.eq(CANDIDATE)&old.seed.eq(42))]
    for current_mask,old_mask in cases:
        a,b=[f.sort_values(keys).reset_index(drop=True) for f in (weekly.loc[current_mask],old.loc[old_mask])]
        pd.testing.assert_frame_equal(a[keys],b[keys])
        for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
            np.testing.assert_array_equal(a[column],b[column])


def update_text(path,edit):
    """Avoid overwriting an unrelated documentation update observed during this edit."""
    for _ in range(4):
        before=path.read_bytes();after=edit(before.decode('utf8')).encode('utf8')
        if path.read_bytes()!=before:continue
        temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
        temporary.write_bytes(after)
        if path.read_bytes()!=before:
            temporary.unlink();continue
        temporary.replace(path);return
    raise RuntimeError(f'document changed repeatedly; retry archival: {path}')


def archive_completion(out,metrics,summary):
    out=Path(out);main=metrics.query(FOCUS+' and ensemble').set_index('arm')
    a=main.loc[CANDIDATE]
    member=summary.query(FOCUS+' and comparison == "ensemble_vs_members" and cohort == "all5"').set_index('candidate_arm').loc[CANDIDATE]
    below=int(member.mdd_improvement_positive_count)
    stamp=pd.Timestamp.now(tz='Asia/Shanghai').isoformat()
    result=f'候选池全比较五seed集成年化{a.cagr*100:.2f}%/MDD{a.max_drawdown*100:.2f}%/Sharpe{a.sharpe:.3f}/周均换手{a.mean_turnover*100:.2f}%，回撤低于自身{below}/5成员。'
    report_path=RESULT_REL
    metric_path=(out/'report/metrics.csv').relative_to(ROOT).as_posix()
    def tree_edit(text):
        graph=json.loads(text);nodes=[node for node in graph['nodes'] if node['id']=='anchor-judge-seeds']
        assert len(nodes)==1,'register stable anchor-judge-seeds node before publication'
        node=nodes[0];node['status']='complete';node['status_as_of']=stamp
        notes=node.get('notes',{})
        if not isinstance(notes,dict):notes={'原登记':notes}
        notes.update(结果=result,复现与边界='八个新头、发现seed42复用，全部12轮408周；Top100/Bottom50候选池全比较，不是580全池。all5/new4分列，已读历史探索性复检。')
        node['notes']=notes
        sources=node.setdefault('sources',[])
        for kind,path in (('report',report_path),('metrics',metric_path)):
            if not any(item['path']==path for item in sources):sources.append(dict(kind=kind,path=path))
        node['effects']=[e for e in node.get('effects',[]) if e.get('source') not in (report_path,metric_path)]
        for control in CONTROLS:
            b=main.loc[control]
            for field,label,unit,scale in (('cagr','净CAGR','%',100),('max_drawdown','最大回撤','%',100),
                ('sharpe','Sharpe','',1),('mean_turnover','周均双边换手','%',100)):
                node['effects'].append(dict(metric=label,condition=f'历史297周LS50，10bp/8.35%，五seed实际排名集成；对照{control}',
                    unit=unit,control=float(b[field]*scale),candidate=float(a[field]*scale),
                    delta=float((a[field]-b[field])*scale),source=metric_path))
        node['effects'].append(dict(metric='集成MDD低于自身单seed数',condition='历史297周LS50，10bp/8.35%，全部五个成员',
            unit='个（共5）',candidate=below,source=report_path))
        graph['queue_as_of']=stamp
        return json.dumps(graph,ensure_ascii=False,indent=2)+'\n'
    update_text(ROOT/'docs/experiment_tree.json',tree_edit)
    line='128维全比较裁判五seed（完成）：[协议](research_20261120_anchor_judge_seeds_protocol.md) · [逐年四指标与稳定性](research_20261120_anchor_judge_seeds_results.md)。'+result+'三个同口径五seed对照、64800周账本及发现seed42复现通过，非全股票池全比较。'
    def index_edit(text):
        lines=text.splitlines();matches=[i for i,value in enumerate(lines) if value.startswith('128维全比较裁判五seed')]
        assert len(matches)==1,'registered INDEX entry missing/duplicated'
        lines[matches[0]]=line
        return '\n'.join(lines)+'\n'
    update_text(ROOT/'docs/INDEX.md',index_edit)
    heading='## 2026-11-20 128维全比较裁判五seed完成'
    paragraph=result+'对应单seed/all5/new4、三个对照实际集成、压力费用及逐年表均保留；同seed配对和8周区间见报告，未按历史删成员或调规则。[完整结果](research_20261120_anchor_judge_seeds_results.md)。'
    def ledger_edit(text):
        if heading not in text:return text.rstrip()+'\n\n'+heading+'\n\n'+paragraph+'\n'
        start=text.index(heading);end=text.find('\n## ',start+len(heading))
        return text[:start]+heading+'\n\n'+paragraph+'\n'+(text[end:] if end!=-1 else '')
    update_text(ROOT/'docs/experiment_ledger.md',ledger_edit)
    command=ROOT/'scripts/render_experiment_tree.py'
    subprocess.run([sys.executable,str(command)],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(command),'--check'],cwd=ROOT,check=True)


def publish(out=OUT):
    out=Path(out);report=out/'report';weekly_path=report/'weekly.parquet'
    weekly=validate(pd.read_parquet(weekly_path));check_reuse(weekly)
    metrics,years=calculate(weekly)
    assert (len(metrics),len(years))==(288,1296)
    stability=aggregate_stats(metrics.loc[~metrics.ensemble],[*BASE,'arm'],CORE)
    annual_stability=aggregate_stats(years.loc[~years.ensemble],[*BASE,'arm','year'],('cumulative',*CORE))
    details,summary=comparisons(metrics);annual,annual_summary=comparisons(years,True)
    blocks=block_comparisons(weekly)
    tables=dict(metrics=metrics,yearly=years,stability=stability,yearly_stability=annual_stability,
        comparisons=details,comparison_summary=summary,yearly_comparisons=annual,
        yearly_comparison_summary=annual_summary,paired=blocks)
    for name,table in tables.items():table.to_csv(report/f'{name}.csv',index=False)
    conclusions=[]
    for row in summary.query(FOCUS+' and comparison == "candidate_vs_control"').itertuples():
        conclusions.append(f'对{row.control_arm}，{row.cohort}：CAGR较高{row.cagr_delta_positive_count}/{row.seed_count}、'
            f'Sharpe较高{row.sharpe_delta_positive_count}/{row.seed_count}、MDD较低{row.mdd_improvement_positive_count}/{row.seed_count}；'
            f'平均CAGR差{row.cagr_delta_mean*100:+.2f}、MDD改善{row.mdd_improvement_mean*100:+.2f}个百分点。')
    for row in summary.query(FOCUS+' and comparison == "ensemble_candidate_vs_control"').itertuples():
        conclusions.append(f'实际排名集成对{row.control_arm}：CAGR差{row.cagr_delta_mean*100:+.2f}、MDD改善'
            f'{row.mdd_improvement_mean*100:+.2f}个百分点，Sharpe差{row.sharpe_delta_mean:+.3f}。')
    inputs=[Path(__file__),ROOT/PROTOCOL_REL,ROOT/'scripts/report_linear_seed_ensemble.py',ROOT/'scripts/report_rolling_anchor_seeds.py',
        weekly_path,PARENT/'report/weekly.parquet',*[out/name for name in ('input_manifest.json','rule_lock.json','all_validation_locked.json','specs.json')]]
    for path in inputs:
        assert path.is_file(),path
        if path.suffix=='.json':json.loads(path.read_text(encoding='utf8'))
    inputs += [p for p in out.rglob('*') if p.is_file() and p.parent!=report and
               (p.suffix=='.pt' or ('lock' in p.name and p.suffix=='.json') or p.name.endswith('ranks.parquet'))]
    hashes={str(p):sha(p) for p in sorted(set(inputs))+[report/f'{name}.csv' for name in tables]}
    doc=ROOT/RESULT_REL
    text=['# 对齐128维候选池全比较裁判：五seed与排名集成',
        '2026-11-20 Asia/Shanghai。complete。[冻结协议](research_20261120_anchor_judge_seeds_protocol.md)。',
        '## 结论',*conclusions,
        'all5为42–46，new4为新增43–46；seed42是已读发现样本，五seed共享同一段历史市场。'
        '完整报告全部成员、对照与费用，不按收益/回撤删seed、改网络或选择规则，不把个别胜出称为普适优势。',
        '## 比较边界与方法',
        '本批是Top100多头/Bottom50空头候选池内的全比较，不是取消预筛后的580只股票全池。'
        '每股131维输入由128项历史锚点余弦相似度与3项主干分数/排名信息组成；'
        '128维是跨折共同锚点表示，消除共同正交旋转/置换，不保证非线性几何完全对齐。',
        '五seed分别使用自己截止2010/2014的e8模型产生2010–2013/2014–2017滚动样本外表示，408成熟监督周。'
        '最终主干各腿按原已锁三轮分别算锚点关系再平均；不直接平均不同模型的原始隐藏坐标。'
        'seed42原头和账本复用，43–46新增八个头，各12轮、每轮408次更新、共4896步。'
        '同一反对称裁判输出.5*tanh有界pair残差，沿原图聚合修正主干分数；候选优先、池外原排序保留。',
        '所有新头按完整2018–2020验证153周分腿10bp净Sharpe选轮，平局早优；全锁后才生成新历史结果。'
        '历史2021-01-08至2026-10-23决策297周，末次退出2026-11-02。L20/S10各满预算，LS50各50%；'
        '主费10bp＋8.35%年借券，压力30bp＋12%。候选资格/流动性、执行、现金和缺失估值沿原口径。',
        '五seed在同一完整可用池平均完整归一化秩，整数Borda/symbol平局，先集成长20，再共同排除重算成员空侧。'
        'S10不排多头。集成重新选股执行，不能用单seed指标均值或成员周收益均值替代实际集成。'
        '年度收益为累计，年度MDD从1起，Sharpe按周sqrt52，双边换手跨年连续，2026非全年。',
        '## 主费用LS50全期',display(metrics.query(FOCUS).sort_values(['ensemble','seed','arm'])),
        '## 跨seed稳定性',stability_display(stability.query(FOCUS)),
        '## 同seed、实际集成及自身成员比较',comparison_display(summary.query(FOCUS)),
        '## 逐年收益、最大回撤、Sharpe及换手',display(years.query(FOCUS).sort_values(['year','ensemble','seed','arm']),annual=True),
        '完整逐年稳定性、all5/new4改善数及每seed差值见yearly_stability.csv、yearly_comparisons.csv、yearly_comparison_summary.csv。',
        '## 压力费用',display(metrics.query('phase=="test" and book=="LS50" and trade_bps==30').sort_values(['ensemble','seed','arm'])),
        '## 配对不确定性',blocks.query(FOCUS).to_markdown(index=False,floatfmt='.3f'),
        '只对历史使用同周8周移动块5000次重抽样，单位bp/周。single_weekly_mean为成员周收益均值差，不是实际排名集成。'
        '区间未作多重比较校正，历史已读，跨零不能解释为严格等效。',
        '## 验收与证据',
        '64800周账本、288全期和1296年度指标覆盖四臂各五seed及四个实际集成；日期、费用分解及独立指标公式交叉核对通过。'
        '三个控制的全部账本及候选seed42账本精确匹配父批。主运行器检查训练来源/预算/选轮/实际排名排除，'
        '指标重算不代替接线审计。完整输入/源码/原头锁见input_manifest.json、specs.json和all_validation_locked.json。',
        '`python scripts/report_anchor_judge_seeds.py --out outputs/anchor_judge_seeds_v1`；本页完成后同步稳定实验树节点、INDEX与台账，'
        '树重新渲染并校验通过才提交report/complete.json。共享可变导航不绑定到研究输入或完成哈希。',
        *[f'- `{p}`：`{h}`' for p,h in hashes.items() if Path(p).name in ('input_manifest.json','weekly.parquet','metrics.csv','all_validation_locked.json')],
        '## 限制',
        '固定幸存池、回溯行业/复权、券源及成交/估值代理限制继承；未验证未读市场期或真实成交。'
        '初始化重复不恢复历史独立性。权重/原始产物仅本机，未部署、未新增超参搜索。']
    doc.write_text('\n\n'.join(text)+'\n',encoding='utf8')
    archive_completion(out,metrics,summary)
    write_json(report/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics_rows=len(metrics),
        yearly_rows=len(years),independent_metrics_audit='pass',seeds=list(SEEDS),evidence_sha256=hashes,
        results_sha256=sha(doc),source_sha256=sha(Path(__file__)),archive='stable node, INDEX, ledger and tree render/check passed'))
    print('complete: four matched five-seed systems, full-graph judge ensemble and completion archive',flush=True)
    return metrics,years,summary


def self_check():
    dates=pd.date_range('2021-01-08',periods=297,freq='W-FRI')
    base=pd.DataFrame(dict(date=dates,net=np.resize([.01,-.02,.005,.003],len(dates)),turnover=.9,
        entry_at=dates+pd.Timedelta(days=3),exit_at=dates+pd.Timedelta(days=10)))
    pieces=[]
    for arm in ARMS:
        for seed in (-1,*SEEDS):
            pieces.append(base.assign(phase='test',book='LS50',trade_bps=10,borrow_annual=.0835,arm=arm,
                seed=seed,ensemble=seed==-1,net=base.net+(.0002 if arm==CANDIDATE else 0),
                turnover=base.turnover-(.1 if arm==CANDIDATE else 0)))
    weekly=pd.concat(pieces,ignore_index=True);metrics,years=calculate(weekly)
    assert (len(metrics),len(years))==(24,144)
    details,summary=comparisons(metrics);assert len(details)==38
    for cohort,count in (('all5',5),('new4',4)):
        rows=summary.query('comparison=="candidate_vs_control" and cohort==@cohort')
        assert len(rows)==3 and rows.cagr_delta_positive_count.eq(count).all() and rows.turnover_reduction_positive_count.eq(count).all()
    annual,annual_summary=comparisons(years,True)
    assert len(annual)==38*6 and 'cumulative_delta_mean' in annual_summary
    blocks=block_comparisons(weekly);assert len(blocks)==44
    np.testing.assert_allclose(blocks.query('comparison=="single_weekly_mean"').mean_delta_bps,2.,rtol=0,atol=1e-10)
    saved_root,saved_run=ROOT,subprocess.run;calls=[]
    try:
        with tempfile.TemporaryDirectory() as directory:
            globals()['ROOT']=Path(directory);docs=ROOT/'docs';docs.mkdir()
            tree=dict(nodes=[dict(id='anchor-judge-seeds',status='waiting',notes={'登记':'preserve'},sources=[],effects=[])])
            (docs/'experiment_tree.json').write_text(json.dumps(tree),encoding='utf8')
            (docs/'INDEX.md').write_text('before\n128维全比较裁判五seed（等待）：old\nafter\n',encoding='utf8')
            (docs/'experiment_ledger.md').write_text('unrelated\n',encoding='utf8')
            subprocess.run=lambda argv,**kw:calls.append(argv)
            for _ in range(2):archive_completion(ROOT/'outputs/anchor_judge_seeds_v1',metrics,summary)
            graph=json.loads((docs/'experiment_tree.json').read_text(encoding='utf8'));node=graph['nodes'][0]
            assert node['status']=='complete' and node['notes']['登记']=='preserve' and len(node['effects'])==13
            assert len(node['sources'])==2 and all(e['source'] in {s['path'] for s in node['sources']} for e in node['effects'])
            assert (docs/'experiment_ledger.md').read_text(encoding='utf8').count('## 2026-11-20 128维全比较裁判五seed完成')==1
            assert (docs/'INDEX.md').read_text(encoding='utf8').startswith('before\n128维全比较裁判五seed（完成）')
            assert len(calls)==4 and calls[-1][-1]=='--check'
    finally:globals()['ROOT']=saved_root;subprocess.run=saved_run
    print('self-check passed: paired metrics, all5/new4, annual comparisons, CI direction and idempotent isolated archival',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();self_check() if args.self_check else publish(args.out)
