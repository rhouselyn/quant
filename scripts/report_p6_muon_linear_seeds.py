"""Original raw-feature linear reranking of the five P6 Muon/SquaredReLU seeds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import report_pseries_linear_seeds as r
from report_anchor_judge_seeds import update_text

ROOT=r.ROOT
OUT=ROOT/'outputs/p6_muon_linear_seeds_v1'
PARENT=ROOT/'outputs/p6_muon_seeds_v1'
FAMILY='P6_MUON_SQRELU'
ARMS=(FAMILY+'_direct',FAMILY+'_linear')
SEEDS=r.SEEDS
PROTOCOL_REL='docs/research_20261120_p6_muon_linear_seeds_protocol.md'
RESULT_REL='docs/research_20261120_p6_muon_linear_seeds_results.md'
FOCUS='phase=="test" and book=="LS50" and trade_bps==10'


def pair_specs(reference=False):
    direct,linear=ARMS
    pairs=[('linear_vs_direct',linear,seed,direct,seed,seed) for seed in SEEDS]
    pairs.append(('ensemble_linear_vs_direct',linear,-1,direct,-1,-1))
    for arm in ARMS:pairs += [('ensemble_vs_members',arm,-1,arm,seed,seed) for seed in SEEDS]
    if reference:
        pairs += [('B0_linear_system_reference',linear,seed,'B0_linear',seed,seed) for seed in SEEDS]
        for mode in ('direct','linear'):
            pairs.append(('B0_ensemble_reference',FAMILY+'_'+mode,-1,'B0_'+mode,-1,-1))
    return pairs


def bind():
    r.FAMILIES=(FAMILY,);r.ARMS=ARMS;r.pair_specs=pair_specs


def validate(frame,reference=False):
    frame=frame.copy();frame.date=pd.to_datetime(frame.date)
    assert len(frame)==32400 and set(frame.arm)==set(('B0_direct','B0_linear') if reference else ARMS)
    assert frame.ensemble.eq(frame.seed.eq(-1)).all()
    assert not frame.duplicated([*r.BASE,'arm','seed','date']).any()
    np.testing.assert_allclose(frame.borrow_annual,frame.trade_bps.map({10:.0835,30:.12}),rtol=0,atol=0)
    np.testing.assert_allclose(frame.net,frame.gross_ret-frame.trading_cost-frame.borrow_cost,rtol=0,atol=1e-12)
    cases={(phase,book,fee) for phase in ('validation','test') for book in ('L20','S10','LS50') for fee in (10,30)}
    for arm in set(frame.arm):
        for seed in (-1,*SEEDS):
            member=frame.loc[frame.arm.eq(arm)&frame.seed.eq(seed)]
            assert set(member[['phase','book','trade_bps']].itertuples(index=False,name=None))==cases
    return frame


def archive_completion(out,metrics,summary):
    out=Path(out);main=metrics.query(FOCUS+' and ensemble').set_index('arm');a,b=(main.loc[arm] for arm in ARMS[::-1])
    member=summary.query(FOCUS+' and comparison=="ensemble_vs_members" and cohort=="all5"').set_index('candidate_arm').loc[ARMS[1]]
    below=int(member.mdd_improvement_positive_count);stamp=pd.Timestamp.now(tz='Asia/Shanghai').isoformat()
    result=f'新P6旧线性五seed集成年化{a.cagr*100:.2f}%/MDD{a.max_drawdown*100:.2f}%/Sharpe{a.sharpe:.3f}/周均换手{a.mean_turnover*100:.2f}%，回撤低于自身{below}/5成员；相对直接集成年化差{(a.cagr-b.cagr)*100:+.2f}、MDD改善{(b.max_drawdown-a.max_drawdown)*100:+.2f}个百分点。'
    metric_path=(out/'report/metrics.csv').relative_to(ROOT).as_posix()
    def tree_edit(text):
        graph=json.loads(text);nodes=[n for n in graph['nodes'] if n['id']=='p6-muon-linear-seeds']
        assert len(nodes)==1,'register stable p6-muon-linear-seeds node before publication'
        node=nodes[0];node.update(status='complete',status_as_of=stamp)
        notes=node.get('notes',{})
        if not isinstance(notes,dict):notes={'原登记':notes}
        notes.update(结果=result,复现与边界='P6 Muon/SquaredReLU各seed独立2010/2014八轮前缀，十个12轮408周旧33维头；直接账本复现、all5/new4分列，已读历史探索性复检。')
        node['notes']=notes;sources=node.setdefault('sources',[])
        for kind,path in (('report',RESULT_REL),('metrics',metric_path)):
            if not any(source['path']==path for source in sources):sources.append(dict(kind=kind,path=path))
        node['effects']=[e for e in node.get('effects',[]) if e.get('source') not in (RESULT_REL,metric_path)]
        for field,label,unit,scale in (('cagr','净CAGR','%',100),('max_drawdown','最大回撤','%',100),('sharpe','Sharpe','',1),('mean_turnover','周均双边换手','%',100)):
            node['effects'].append(dict(metric=label,condition='297周历史LS50，10bp/8.35%，五seed实际排名集成，新P6旧线性对新P6直接',
                unit=unit,control=float(b[field]*scale),candidate=float(a[field]*scale),delta=float((a[field]-b[field])*scale),source=metric_path))
        node['effects'].append(dict(metric='线性集成MDD低于自身成员数',condition='297周历史LS50，10bp/8.35%，全部五成员',
            unit='个（共5）',candidate=below,source=RESULT_REL))
        graph['queue_as_of']=stamp
        return json.dumps(graph,ensure_ascii=False,indent=2)+'\n'
    update_text(ROOT/'docs/experiment_tree.json',tree_edit)
    prefix='P6组合旧线性五seed'
    def index_edit(text):
        lines=text.splitlines();positions=[i for i,line in enumerate(lines) if line.startswith(prefix)]
        assert len(positions)==1,'registered INDEX entry missing or duplicated'
        lines[positions[0]]=prefix+'（完成）：[协议](research_20261120_p6_muon_linear_seeds_protocol.md) · [逐年四指标与稳定性](research_20261120_p6_muon_linear_seeds_results.md)。'+result
        return '\n'.join(lines)+'\n'
    update_text(ROOT/'docs/INDEX.md',index_edit)
    heading='## 2026-11-20 P6组合旧线性五seed完成'
    def ledger_edit(text):
        paragraph=result+'单seed、all5/new4、两费档、实际集成/成员及旧B0系统参考均保留。[完整结果](research_20261120_p6_muon_linear_seeds_results.md)。'
        if heading not in text:return text.rstrip()+'\n\n'+heading+'\n\n'+paragraph+'\n'
        start=text.index(heading);end=text.find('\n## ',start+len(heading))
        return text[:start]+heading+'\n\n'+paragraph+'\n'+(text[end:] if end!=-1 else '')
    update_text(ROOT/'docs/experiment_ledger.md',ledger_edit)
    command=ROOT/'scripts/render_experiment_tree.py'
    subprocess.run([sys.executable,str(command)],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(command),'--check'],cwd=ROOT,check=True)


def publish(out=OUT):
    bind();out=Path(out);report=out/'report';weekly_path=report/'weekly.parquet'
    weekly=validate(pd.read_parquet(weekly_path));reference_path=report/'direct_reference.parquet'
    assert r.check_direct_reference(weekly,reference_path),'required raw-score direct reference missing'
    parent=pd.read_parquet(PARENT/'report/weekly.parquet');parent.date=pd.to_datetime(parent.date)
    parent=parent.loc[parent.arm.eq(FAMILY)].copy();parent.arm=parent.arm+'_direct'
    ref=pd.read_parquet(reference_path);ref.date=pd.to_datetime(ref.date);keys=[*r.BASE,'arm','seed','date']
    parent,ref=[f.sort_values(keys).reset_index(drop=True) for f in (parent,ref)]
    pd.testing.assert_frame_equal(parent[keys],ref[keys])
    for col in ('net','gross_ret','turnover','trading_cost','borrow_cost'):np.testing.assert_array_equal(parent[col],ref[col])
    metrics,years=r.calculate(weekly);assert (len(metrics),len(years))==(144,648)
    stability=r.aggregate_stats(metrics.loc[~metrics.ensemble],[*r.BASE,'arm'],r.CORE)
    yearly_stability=r.aggregate_stats(years.loc[~years.ensemble],[*r.BASE,'arm','year'],('cumulative',*r.CORE))
    reference=validate(pd.read_parquet(r.B0_REFERENCE),True);ref_metrics,ref_years=r.calculate(reference)
    combined=pd.concat([weekly,reference],ignore_index=True)
    details,summary=r.comparisons(pd.concat([metrics,ref_metrics],ignore_index=True),reference=True)
    annual,annual_summary=r.comparisons(pd.concat([years,ref_years],ignore_index=True),annual=True,reference=True)
    blocks=r.block_comparisons(combined,True)
    tables=dict(metrics=metrics,yearly=years,stability=stability,yearly_stability=yearly_stability,
        B0_reference_metrics=ref_metrics,B0_reference_yearly=ref_years,comparisons=details,comparison_summary=summary,
        yearly_comparisons=annual,yearly_comparison_summary=annual_summary,paired=blocks)
    for name,table in tables.items():table.to_csv(report/f'{name}.csv',index=False)
    metadata=[out/name for name in ('input_manifest.json','rule_lock.json','parents_manifest.json','all_validation_locked.json','specs.json','oof_manifest.json')]
    for path in metadata:
        assert path.is_file(),path
        json.loads(path.read_text(encoding='utf8'))
    provenance=[Path(__file__),ROOT/PROTOCOL_REL,ROOT/'scripts/run_p6_muon_linear_seeds.py',ROOT/'scripts/report_pseries_linear_seeds.py',
        ROOT/'scripts/run_pseries_linear_seeds.py',ROOT/'scripts/report_anchor_judge_seeds.py',ROOT/'scripts/report_linear_seed_ensemble.py',
        ROOT/'scripts/report_rolling_anchor_seeds.py',weekly_path,reference_path,PARENT/'report/weekly.parquet',r.B0_REFERENCE,*metadata]
    provenance += [path for path in out.rglob('*') if path.is_file() and path.parent!=report and
        (path.suffix=='.pt' or ('lock' in path.name and path.suffix=='.json') or path.name.endswith('ranks.parquet'))]
    hashes={str(path):r.sha(path) for path in sorted(set(provenance))+[report/f'{name}.csv' for name in tables]}
    findings=[]
    for row in summary.query(FOCUS+' and comparison=="linear_vs_direct"').itertuples():
        findings.append(f'{row.cohort}：旧线性对同seed直接排序，年化较高{row.cagr_delta_positive_count}/{row.seed_count}、'
            f'Sharpe较高{row.sharpe_delta_positive_count}/{row.seed_count}、回撤较低{row.mdd_improvement_positive_count}/{row.seed_count}；'
            f'平均年化差{row.cagr_delta_mean*100:+.2f}、MDD改善{row.mdd_improvement_mean*100:+.2f}个百分点。')
    for row in summary.query(FOCUS+' and comparison=="ensemble_linear_vs_direct"').itertuples():
        findings.append(f'实际排名集成：年化差{row.cagr_delta_mean*100:+.2f}、MDD改善{row.mdd_improvement_mean*100:+.2f}个百分点，Sharpe差{row.sharpe_delta_mean:+.3f}。')
    doc=ROOT/RESULT_REL
    text=['# P6＋Muon＋Squared ReLU接旧线性：五seed及排名集成',
        '2026-11-20 Asia/Shanghai。complete。[冻结协议](research_20261120_p6_muon_linear_seeds_protocol.md)。',
        '## 结论',*findings,
        'all5为42–46，new4为43–46；五个初始化共享市场路径，并非五份独立市场证据。全部成员、费用和预注册路径保留，不按历史删seed或修改选轮。',
        '## 方法与样本外边界',
        '单一家族P6＋Muon＋Squared ReLU，复用最终2018五seed主干及原多空三轮选择锁。'
        '各seed独立训练截止2010/2014的八轮前缀，输出2010–2013/2014–2017滚动样本外分数，十个前缀共80轮。'
        '不使用最终2018模型回填元训练输入。原P6 faithful_mean_nll及.1组内pair、Muon路由和时间FFN激活全部保留。',
        '精排输入为原30特征加方向统一主干分数、候选秩/N及与入选边界分差，共33维，不读取128隐藏向量。'
        '金融先按已锁三轮融合raw mu，再对完整事前可用截面做一次zscore；直接排序账本必须逐周复现父原单位结果。'
        '保留410输入周、408成熟监督周、Top100/Bottom50候选优先和池外原排序、.25*tanh修正、边界/收益差加权pair logistic、'
        '.01残差平方罚和日期等权标准化。十个头各12轮408周=4896更新，AdamW .001/.01，与原P系列预算一致。',
        '每腿按完整2018–2020验证153周10bp净Sharpe选头，平局早优；全部十头锁后才生成新历史精排。'
        '历史2021-01-08至2026-10-23决策297周，末次退出11月2日。L20/S10满预算，LS50各半，10bp＋8.35%年借券、压力30bp＋12%。'
        '年度收益累计，MDD从1起，Sharpe按周sqrt52，双边换手跨年连续；2026非全年。',
        '五seed平均完整共同池归一化秩，整数Borda/symbol平局；先集成长20，再共同排除重算各成员空侧，S10不排多头。'
        '实际重新选股的排名集成与单seed指标均值、成员周收益均值分开。',
        '## 主费用LS50全期',r.display(metrics.query(FOCUS).sort_values(['ensemble','seed','arm'])),
        '## 跨seed稳定性',r.stability_display(stability.query(FOCUS)),
        '## 同seed和集成比较',r.comparison_display(summary.query(FOCUS)),
        'B0_linear_system_reference和B0_ensemble_reference跨主干，属于完整系统参考；不能把差额解释为精排的单因素增量。',
        '## 逐年四指标',r.display(years.query(FOCUS).sort_values(['year','ensemble','seed','arm']),True),
        '年度稳定性和配对改善数另见yearly_stability.csv、yearly_comparisons.csv与yearly_comparison_summary.csv。',
        '## 费用压力',r.display(metrics.query('phase=="test" and book=="LS50" and trade_bps==30').sort_values(['ensemble','seed','arm'])),
        '## 旧B0直接/线性参考',r.display(ref_metrics.query(FOCUS+' and ensemble').sort_values('arm')),
        'B0参考独立列出，不混入本批32400行主表或本家族seed标准差。',
        '## 配对不确定性',blocks.query(FOCUS).to_markdown(index=False,floatfmt='.3f'),
        '只对历史使用同周8周移动块5000次，单位bp/周；single_weekly_mean不是实际排名集成。多次比较未校正，历史已读，区间跨零不代表严格等效。',
        '## 验收与复现',
        '32400周、144全期、648年度主指标覆盖单seed与实际集成，独立公式交叉核验。父五seed及集成的直接账本逐列精确复现；'
        'OOF前缀、模型/输入和选轮/预算接线结合运行器及各manifest核对，指标重算不替代来源审计。完成时同步稳定实验树、INDEX和台账，render/check后才写complete。',
        '`python scripts/report_p6_muon_linear_seeds.py --out outputs/p6_muon_linear_seeds_v1`；完整两费档三组合见report CSV。',
        '## 证据与限制',
        *[f'- `{path}`：`{digest}`' for path,digest in hashes.items() if Path(path).name in ('input_manifest.json','metrics.csv','weekly.parquet','all_validation_locked.json','oof_manifest.json')],
        '仅已读历史探索复检，继承固定幸存池、回溯行业/复权、券源/成交及估值代理限制。尚未验证新市场或真实成交；权重和原始数据仅本机，未部署或增超参网格。']
    doc.write_text('\n\n'.join(text)+'\n',encoding='utf8')
    archive_completion(out,metrics,summary)
    r.write_json(report/'complete.json',dict(status='complete',weekly_rows=len(weekly),metrics_rows=len(metrics),yearly_rows=len(years),
        independent_metrics_audit='pass',families=[FAMILY],seeds=list(SEEDS),direct_reference_checked=True,evidence_sha256=hashes,
        results_sha256=r.sha(doc),source_sha256=r.sha(Path(__file__)),archive='tree, INDEX, ledger and render/check passed'))
    print('complete: P6 Muon/SquaredReLU old linear, five seeds and two executable rank ensembles',flush=True)


def self_check():
    bind();dates=pd.date_range('2021-01-08',periods=297,freq='W-FRI')
    base=pd.DataFrame(dict(date=dates,net=np.resize([.01,-.02,.005],len(dates)),turnover=.9,
        entry_at=dates+pd.Timedelta(days=3),exit_at=dates+pd.Timedelta(days=10)))
    pieces=[]
    for arm in (*ARMS,'B0_direct','B0_linear'):
        for seed in (-1,*SEEDS):
            extra=(.0003 if seed==-1 else .0001) if arm==ARMS[1] else 0.
            pieces.append(base.assign(phase='test',book='LS50',trade_bps=10,borrow_annual=.0835,arm=arm,seed=seed,
                ensemble=seed==-1,net=base.net+extra,turnover=base.turnover-(.1 if arm==ARMS[1] else 0)))
    weekly=pd.concat(pieces,ignore_index=True);metrics,years=r.calculate(weekly)
    details,summary=r.comparisons(metrics,reference=True);assert len(details)==23
    for cohort,count in (('all5',5),('new4',4)):
        rows=summary.query('comparison=="linear_vs_direct" and cohort==@cohort')
        assert len(rows)==1 and rows.cagr_delta_positive_count.iloc[0]==count
    annual,_=r.comparisons(years,annual=True,reference=True);assert len(annual)==23*6
    blocks=r.block_comparisons(weekly,True);assert len(blocks)==25
    np.testing.assert_allclose(blocks.query('comparison=="single_weekly_mean"').mean_delta_bps,1.,rtol=0,atol=1e-10)
    saved_root,saved_run=ROOT,subprocess.run;calls=[]
    try:
        with tempfile.TemporaryDirectory() as directory:
            globals()['ROOT']=Path(directory);docs=ROOT/'docs';docs.mkdir()
            (docs/'experiment_tree.json').write_text(json.dumps(dict(nodes=[dict(id='p6-muon-linear-seeds',notes={'登记':'preserve'},sources=[])])),encoding='utf8')
            (docs/'INDEX.md').write_text('before\nP6组合旧线性五seed（等待）：old\nafter\n',encoding='utf8')
            (docs/'experiment_ledger.md').write_text('unrelated\n',encoding='utf8')
            subprocess.run=lambda argv,**kwargs:calls.append(argv)
            for _ in range(2):archive_completion(ROOT/'outputs/p6_muon_linear_seeds_v1',metrics.loc[metrics.arm.isin(ARMS)],summary)
            node=json.loads((docs/'experiment_tree.json').read_text(encoding='utf8'))['nodes'][0]
            assert node['status']=='complete' and node['notes']['登记']=='preserve' and len(node['effects'])==5
            assert len(node['sources'])==2 and len(calls)==4 and calls[-1][-1]=='--check'
            assert (docs/'experiment_ledger.md').read_text(encoding='utf8').count('## 2026-11-20 P6组合旧线性五seed完成')==1
    finally:globals()['ROOT']=saved_root;subprocess.run=saved_run
    print('self-check passed: one-family pairs, all5/new4, B0 reference, annual/CI and isolated idempotent archive',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args();self_check() if args.self_check else publish(args.out)
