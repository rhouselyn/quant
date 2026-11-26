"""Paired 443-week native/old BCE with the original 473-week frozen reference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_p6_linear_native_bce443 as n
import report_p6_linear_native_bce as old_report
from eval_weekly_architecture import replay
from report_rolling_anchor_seeds import checked_stats,paired
from report_anchor_judge_seeds import update_text

ROOT,OUT=n.ROOT,n.OUT
RESULT_REL='docs/research_20261123_p6_linear_native_bce443_results.md'


def replay_policies(signals):
    frozen=old_report.frozen;_,frame,schedule=frozen.evaluation_frame('test');days=n.phases()['test']
    np.testing.assert_array_equal(schedule.date,days)
    books=frozen.baskets(frozen.cases()[n.n.FAMILY+'_linear'],schedule)
    old=pd.read_csv(frozen.SIGNAL,parse_dates=['date']).set_index('date').reindex(days);assert old.fixed_5.notna().all()
    policies=[]
    for arm in n.ARMS:
        for rule,lo,hi in (('wide',.4,.7),('full',0.,1.)):
            policies.append((arm,rule,np.where(signals[arm].to_numpy()>0,hi,lo)))
    policies += [('old473_frozen','full',old.fixed_5.gt(0).to_numpy(float)),('fixed50','fixed50',np.full(295,.5))]
    pieces=[]
    for arm,rule,weights in policies:
        chosen=books['LS50'] if arm=='fixed50' else {day:(books['L20'][day][0],books['S10'][day][1]) for day in days}
        def picker(rows,ln,sn,lw,sw):
            long,short=chosen[rows.date.iloc[0]]
            return {(side,symbol):weight/count for side,count,names,weight in ((1,20,long,lw),(-1,10,short,sw))
                if weight>0 for symbol in names}
        for fee,borrow in ((10,.0835),(30,.12)):
            week,_=replay(frame,days,(20,10,.5,.5),fee,borrow,long_share_by_date=dict(zip(days,weights)),target_picker=picker)
            week=week.rename(columns={'close_fallback':'exit_blocked_or_absent'}).merge(schedule,on='date',validate='one_to_one')
            pieces.append(week.assign(arm=arm,rule=rule,trade_bps=fee,borrow_annual=borrow))
    weekly=pd.concat(pieces,ignore_index=True)
    assert len(weekly)==5900 and len(weekly.loc[weekly.arm.isin(n.ARMS)])==4720
    assert not weekly.duplicated(['arm','rule','trade_bps','date']).any()
    np.testing.assert_allclose(weekly.net,weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost,rtol=0,atol=1e-12)
    archive=pd.read_parquet(ROOT/'outputs/p6_linear_frozen_bce_v1/weekly.parquet');archive.date=pd.to_datetime(archive.date)
    for arm,mode in (('old473_frozen','frozen_bce'),('fixed50','fixed50')):
        a=weekly.loc[weekly.arm.eq(arm)].sort_values(['trade_bps','date'])
        b=archive.loc[archive.arm.eq(n.n.FAMILY+'_linear')&archive['mode'].eq(mode)].sort_values(['trade_bps','date'])
        np.testing.assert_array_equal(a.date,b.date)
        for column in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
            np.testing.assert_allclose(a[column],b[column],rtol=0,atol=1e-12)
    return weekly


def comparisons(weekly):
    rows=[]
    for fee,part in weekly.groupby('trade_bps'):
        panel=part.pivot(index='date',columns=['arm','rule'],values='net').sort_index()
        assert len(panel)==295 and panel.notna().all().all()
        pairs=[]
        for arm in n.ARMS:
            for rule in ('wide','full'):
                for control,control_rule in (('old473_frozen','full'),('fixed50','fixed50')):pairs.append((arm,rule,control,control_rule))
        for suffix in ('plain','fixed5'):
            for rule in ('wide','full'):pairs.append(('native_'+suffix,rule,'old443_'+suffix,rule))
        for family in n.FAMILIES:
            for rule in ('wide','full'):pairs.append((family+'_fixed5',rule,family+'_plain',rule))
        for arm,rule,control,control_rule in pairs:
            rows.append(dict(arm=arm,rule=rule,trade_bps=int(fee),control=control,control_rule=control_rule,
                **paired(panel[arm,rule].to_numpy(),panel[control,control_rule].to_numpy())))
    assert len(rows)==48
    return pd.DataFrame(rows)


def archive_completion(metrics):
    table=metrics.query('trade_bps==10 and rule=="full"').set_index('arm')
    a,b,c=(table.loc[arm] for arm in ('native_fixed5','old443_fixed5','old473_frozen'))
    result=f'固定5%全切换：新443周BCE年化{100*a.cagr:.2f}%/MDD{100*a.max_drawdown:.2f}%/Sharpe{a.sharpe:.3f}，匹配旧443周为{100*b.cagr:.2f}%/{100*b.max_drawdown:.2f}%，原473冻结参考为{100*c.cagr:.2f}%/{100*c.max_drawdown:.2f}%。'
    stamp=pd.Timestamp.now(tz='Asia/Shanghai').isoformat();metric_rel='outputs/p6_linear_native_bce443_v1/metrics.csv'
    def edit_tree(text):
        graph=json.loads(text);nodes=[node for node in graph['nodes'] if node['id']=='p6-linear-native-bce443'];assert len(nodes)==1
        node=nodes[0];node.update(status='complete',status_as_of=stamp);notes=node.get('notes',{})
        if not isinstance(notes,dict):notes={'原登记':notes}
        notes.update(结果=result,复现与边界='新旧同443周/123验证/295历史，12头1200步；0/5%及宽/全均保留。旧443对473还改变标准化和增强采样，不是纯30周因果效应；新对旧443改变名单/标签/表示整条管道。')
        node['notes']=notes;sources=node.setdefault('sources',[])
        for kind,path in (('report',RESULT_REL),('metrics',metric_rel)):
            if not any(row['path']==path for row in sources):sources.append(dict(kind=kind,path=path))
        node['effects']=[e for e in node.get('effects',[]) if e.get('source') not in (RESULT_REL,metric_rel)]
        for control,label in ((b,'匹配旧443'),(c,'原473冻结参考')):
            for field,name,unit,scale in (('cagr','净CAGR','%',100),('max_drawdown','最大回撤','%',100),('sharpe','Sharpe','',1),('mean_turnover','周均双边换手','%',100)):
                node['effects'].append(dict(metric=name,condition=f'同新P6线性选股，295周10bp/8.35%，新443固定5%全切换对{label}',unit=unit,
                    candidate=float(a[field]*scale),control=float(control[field]*scale),delta=float((a[field]-control[field])*scale),source=metric_rel))
        graph['queue_as_of']=stamp
        return json.dumps(graph,ensure_ascii=False,indent=2)+'\n'
    update_text(ROOT/'docs/experiment_tree.json',edit_tree)
    def edit_index(text):
        lines=text.splitlines();positions=[i for i,line in enumerate(lines) if line.startswith('新P6线性443周配对BCE')];assert len(positions)==1
        lines[positions[0]]='新P6线性443周配对BCE（完成）：[协议](research_20261123_p6_linear_native_bce443_protocol.md) · [完整逐年与配对结果](research_20261123_p6_linear_native_bce443_results.md)。'+result+'新旧两家族0/5%全保留，旧473仅作完整训练参考。'
        return '\n'.join(lines)+'\n'
    update_text(ROOT/'docs/INDEX.md',edit_index)
    heading='## 2026-11-23 新P6线性443周配对BCE完成'
    def edit_ledger(text):
        entry=heading+'\n\n'+result+'严格只排除既定available全空30周，不再删周；两家族各三编码器×0/5%、原100步f10。新旧配对不是纯编码器因素，旧443对旧473包含统计及采样变化。[完整结果](research_20261123_p6_linear_native_bce443_results.md)。\n'
        if heading not in text:return text.rstrip()+'\n\n'+entry
        start=text.index(heading);end=text.find('\n## ',start+len(heading))
        return text[:start]+entry+(text[end:] if end!=-1 else '')
    update_text(ROOT/'docs/experiment_ledger.md',edit_ledger)
    subprocess.run([sys.executable,str(ROOT/'scripts/render_experiment_tree.py')],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/render_experiment_tree.py'),'--check'],cwd=ROOT,check=True)


def publish():
    n.bind()
    n.verify();prepared=n.read(OUT/'prepared_inputs.json');n.q.verify(prepared);lock=n.read(OUT/'validation_lock.json')
    assert len(lock['selections'])==12 and lock['prepared_sha256']==n.sha(OUT/'prepared_inputs.json')
    trace=pd.read_csv(OUT/'training_loss.csv');assert len(trace)==1200 and lock['trace_sha256']==n.sha(OUT/'training_loss.csv')
    for row in lock['selections']:
        part=trace.loc[trace.arm.eq(row['arm'])&trace.encoder_seed.eq(row['encoder_seed'])].sort_values('step')
        assert part.step.tolist()==list(range(1,101)) and int(part.loc[part.val_bce.idxmin(),'step'])==row['step']
        assert n.sha(row['path'])==lock['heads'][row['path']]
    signals=pd.read_csv(OUT/'signals.csv',parse_dates=['date']);test=signals.loc[signals.phase.eq('test')].set_index('date').reindex(n.phases()['test'])
    assert test[list(n.ARMS)].notna().all().all()
    weekly=replay_policies(test);metrics=[];years=[]
    for key,week in weekly.groupby(['arm','rule','trade_bps','borrow_annual'],sort=True):
        case=dict(zip(['arm','rule','trade_bps','borrow_annual'],key));metrics.append(dict(**case,**checked_stats(week)))
        for year,part in week.groupby(week.date.dt.year):years.append(dict(**case,year=int(year),partial_year=year==2026,**checked_stats(part)))
    metrics,years=pd.DataFrame(metrics),pd.DataFrame(years);assert (len(metrics),len(years))==(20,120)
    members=pd.read_csv(OUT/'member_logits.csv',parse_dates=['date']);quality=[]
    for (phase,arm,seed),part in members.groupby(['phase','arm','seed']):
        quality.append(dict(phase=phase,arm=arm,seed=int(seed),ensemble=False,**old_report.diagnostic(part.logit,part.gap)))
    for family in n.FAMILIES:
        with np.load(OUT/f'{family}_s42_data.npz') as a:labels=dict(validation=a['vy'],test=a['hy'])
        for phase in ('validation','test'):
            part=signals.loc[signals.phase.eq(phase)].set_index('date').reindex(n.phases()[phase])
            for suffix in ('plain','fixed5'):
                arm=family+'_'+suffix;quality.append(dict(phase=phase,arm=arm,seed=-1,ensemble=True,**old_report.diagnostic(part[arm],labels[phase])))
    quality=pd.DataFrame(quality);assert len(quality)==32
    blocks=comparisons(weekly);weekly.to_parquet(OUT/'weekly.parquet',index=False)
    for name,table in dict(metrics=metrics,yearly=years,quality=quality,paired=blocks).items():table.to_csv(OUT/f'{name}.csv',index=False)
    old_signal=pd.read_csv(old_report.frozen.SIGNAL,parse_dates=['date']).set_index('date').reindex(n.phases()['test']).fixed_5
    pd.DataFrame([dict(arm=arm,weeks=295,changed_vs_old473=int(((test[arm]>0)!=(old_signal>0)).sum())) for arm in n.ARMS]).to_csv(OUT/'direction_changes.csv',index=False)
    doc=ROOT/RESULT_REL
    paragraphs=['# 新旧BCE共享443训练周配对重训',
        '2026-11-23 Asia/Shanghai。complete。[冻结协议](research_20261123_p6_linear_native_bce443_protocol.md)。原473失败批及原件保留。',
        '## 主费用完整比较',old_report.display(metrics.query('trade_bps==10')),
        '新443与旧443是名单、对应标签和表征管道的完整系统配对，不是纯编码器信息对照。'
        '旧443与原473还同时改变训练日期、基础样本标准化、增强启用周及随机流选中集合和验证选步，不将差额叫作纯30周因果效应。',
        '## 唯一日期修订',
        '从原473逐项只排除已登记available全空30周，剩余443两家族完全同序；原123验证、295历史不变。'
        'observed非空不等于完整特征可用于模型，未用observed替代available、未补零向量、未改预处理；'
        '每批保留日期在模型forward前强制非空检查，信号40/10与增强50/20不足即停止，不再次删周。',
        '## 两家族与旧参考',
        '新家族使用原新P6＋Muon＋SquaredReLU最终2018五seed分腿三轮raw mu、截面float64 zscore、原33维线性头及完整秩集成选股；'
        '多基础40/增强50，短共同排除多50后取10/增强20，精排边界仍20/10。三个真实e8模型42–44读取归一化final_norm128维和side。'
        '最终2018模型和最终精排头回编码早期BCE训练期仍属于旧法样本内表示/名单，不称严格嵌套OOF。',
        '匹配旧家族保留原三个真实旧编码器best3/2/6、原40/10名单/标签、原123/295输入，基础训练只切相同443。'
        '从原all580旧向量重新生成增强，不截取原708变体；原始z逐项重构基础/vx/hx与已验收old_s缓存完全一致。'
        '旧组沿原groups_for池，未偷偷加入新组的40%流动性限制；新组信号资格沿已登记旧季度代理，实际交易仍用父现代资格。',
        '443中61118随机流选221启用周，使用原legacy日期索引派生种子、每周最多3去重变体；'
        f'实际新/旧变体为{prepared["variants"]["native"]}/{prepared["variants"]["old443"]}。启用周基础.95、变体合计.05，否则基础1，每族总权重443。'
        '各编码器在443基础训练样本独立拟合均值/std+1e-6，0/5%共用。标签仍为各自多40与空10原simple收益均值之和加.08/52，缺失记平，不以未来标签换股。',
        '两族×三编码器×0/5%=12头，共1200全批步；LegPool投影32，Adam .001/.01，100步，第11步起冻结投影。'
        '每头按123验证最低BCE、平局早优，全12头锁后才生成新测试logit，每族/增强各三头raw logit平均。'
        '本地参数化训练器在n_train=473时用真实旧数据复现原训练器100条曲线、选步及全部所选权重，再用于443分母；旧函数与旧批未修改。',
        '实际执行统一父新P6线性五seed原L20/S10，宽档正多70%否则40%、全切换正全多否则全空。'
        '原473固定5%冻结BCE全切换及父LS50固定50/50另作对照；16新费档政策4720周，加1180对照共5900周。'
        '10bp＋8.35%/30bp＋12%，2026非全年，年内MDD从1起、双边换手跨年连续。',
        '## 12头验证选择',pd.DataFrame(lock['selections'])[['arm','encoder_seed','step','val_bce','encoder_sha256']].to_markdown(index=False),
        '## 各头与三头集成方向质量',quality.to_markdown(index=False,floatfmt='.4f'),
        '各家族BCE/准确率对应自己的40/10标签。任务标签改变时，跨族分类指标不能被解释成同一目标的纯预测能力提升；实际交易收益另列。',
        '## 逐年四指标',old_report.display(years.query('trade_bps==10'),True),
        '## 压力费用',old_report.display(metrics.query('trade_bps==30')),
        '## 同日期配对区间',blocks.to_markdown(index=False,floatfmt='.3f'),
        '8周移动块5000次，单位bp/周；所有0/5%和宽/全预先保留，不按历史赢家删臂。历史多次检验未校正多重比较，不把初始化或三编码器当独立市场样本。',
        '## 验收与证据',
        '443日期及30排除集、完整输入与源码副本SHA见input_manifest.json/dates.json，旧缓存和新导出的模型/向量身份见prepared_inputs和exports元数据。'
        '信号基础/增强名单见signal_baskets.csv，缺失原标签逐项见missing_returns.csv，12头1200步与全锁、原473冻结/固定50逐周复现、独立指标公式通过。'
        '完成时同步稳定实验树、INDEX和台账并render/check后才写complete。',
        '`python scripts/report_p6_linear_native_bce443.py`。原始权重/向量仅本机；继承旧日期选择、样本内表示、幸存池、回溯行业/复权、券源和成交估值代理限制，未部署。']
    doc.write_text('\n\n'.join(paragraphs)+'\n',encoding='utf8');archive_completion(metrics);n.verify()
    files=[OUT/name for name in ('weekly.parquet','metrics.csv','yearly.csv','quality.csv','paired.csv','direction_changes.csv','input_manifest.json',
        'rule_lock.json','dates.json','prepared_inputs.json','validation_lock.json','training_loss.csv','signals.csv','member_logits.csv')]+[doc]
    n.write(OUT/'complete.json',dict(status='complete',heads=12,steps=1200,train=443,validation=123,test=295,dropped=30,
        new_weekly_rows=4720,control_weekly_rows=1180,weekly_rows=5900,metric_rows=20,yearly_rows=120,quality_rows=32,
        files={str(path):n.sha(path) for path in files},archive='tree/INDEX/ledger and render/check passed'))


def self_check():
    assert old_report.diagnostic(np.array([-2.,3.,-1.,2.]),np.array([-.1,.1,-.2,.3]))['balanced_accuracy']==1.
    days=pd.date_range('2021-01-08',periods=295,freq='W-FRI');parts=[]
    for fee,borrow in ((10,.0835),(30,.12)):
        for arm,rule in [(a,r) for a in n.ARMS for r in ('wide','full')]+[('old473_frozen','full'),('fixed50','fixed50')]:
            parts.append(pd.DataFrame(dict(date=days,arm=arm,rule=rule,trade_bps=fee,borrow_annual=borrow,
                net=np.resize([.01,-.02,.005],len(days))+(.0001 if arm.startswith('native_') else 0))))
    blocks=comparisons(pd.concat(parts,ignore_index=True));assert len(blocks)==48
    selected=blocks.loc[blocks.arm.str.startswith('native_')&blocks.control.str.startswith('old443_')]
    np.testing.assert_allclose(selected.mean_delta_bps,1.,rtol=0,atol=1e-10)
    print('self-check passed: paired443 system contrasts, original473 reference and48 same-date block comparisons',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=4):self_check() if args.self_check else publish()
