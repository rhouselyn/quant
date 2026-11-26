"""Own-roster P6-linear BCE quality and unchanged stock-book execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_p6_linear_native_bce as n
import replay_p6_linear_frozen_bce as frozen
from eval_weekly_architecture import replay
from report_rolling_anchor_seeds import checked_stats,paired
from report_anchor_judge_seeds import update_text

ROOT,OUT=n.ROOT,n.OUT
RESULT_REL='docs/research_20261123_p6_linear_native_bce_results.md'
PROTOCOL_REL='docs/research_20261123_p6_linear_native_bce_protocol.md'


def diagnostic(logit,gap):
    logit,gap=np.asarray(logit,dtype=float),np.asarray(gap,dtype=float);target=gap>0
    assert len(logit)==len(gap) and np.isfinite(logit).all() and np.isfinite(gap).all()
    correct=(logit>0)==target
    balanced=np.mean([correct[target==value].mean() for value in (False,True) if (target==value).any()])
    return dict(weeks=len(logit),bce=float(np.mean(np.logaddexp(0,logit)-target*logit)),accuracy=float(correct.mean()),
        balanced_accuracy=float(balanced),positive_rate=float((logit>0).mean()),label_positive_rate=float(target.mean()))


def replay_policies(signals):
    _,frame,schedule=frozen.evaluation_frame('test');days=n.phases()['test']
    np.testing.assert_array_equal(schedule.date,days)
    spec=frozen.cases()[n.FAMILY+'_linear'];books=frozen.baskets(spec,schedule)
    old=pd.read_csv(frozen.SIGNAL,parse_dates=['date']).set_index('date').reindex(days)
    assert old.fixed_5.notna().all()
    policies=[]
    for arm in ('native_plain','native_fixed5'):
        for rule,lo,hi in (('wide',.4,.7),('full',0.,1.)):
            policies.append((arm,rule,np.where(signals[arm].to_numpy()>0,hi,lo)))
    policies += [('old_frozen','full',old.fixed_5.gt(0).to_numpy(float)),('fixed50','fixed50',np.full(295,.5))]
    weekly=[]
    for arm,rule,weights in policies:
        chosen=books['LS50'] if arm=='fixed50' else {day:(books['L20'][day][0],books['S10'][day][1]) for day in days}
        def picker(rows,ln,sn,lw,sw):
            long,short=chosen[rows.date.iloc[0]]
            return {(side,symbol):weight/count for side,count,names,weight in ((1,20,long,lw),(-1,10,short,sw))
                if weight>0 for symbol in names}
        for fee,borrow in ((10,.0835),(30,.12)):
            week,_=replay(frame,days,(20,10,.5,.5),fee,borrow,long_share_by_date=dict(zip(days,weights)),target_picker=picker)
            week=week.rename(columns={'close_fallback':'exit_blocked_or_absent'}).merge(schedule,on='date',validate='one_to_one')
            weekly.append(week.assign(arm=arm,rule=rule,trade_bps=fee,borrow_annual=borrow))
    weekly=pd.concat(weekly,ignore_index=True)
    assert len(weekly)==3540 and len(weekly.loc[weekly.arm.str.startswith('native_')])==2360
    assert not weekly.duplicated(['arm','rule','trade_bps','date']).any()
    np.testing.assert_allclose(weekly.net,weekly.gross_ret-weekly.trading_cost-weekly.borrow_cost,rtol=0,atol=1e-12)
    archive=pd.read_parquet(ROOT/'outputs/p6_linear_frozen_bce_v1/weekly.parquet');archive.date=pd.to_datetime(archive.date)
    for arm,mode in (('old_frozen','frozen_bce'),('fixed50','fixed50')):
        a=weekly.loc[weekly.arm.eq(arm)].sort_values(['trade_bps','date'])
        b=archive.loc[archive.arm.eq(n.FAMILY+'_linear')&archive['mode'].eq(mode)].sort_values(['trade_bps','date'])
        np.testing.assert_array_equal(a.date,b.date)
        for col in ('net','gross_ret','turnover','trading_cost','borrow_cost'):
            np.testing.assert_allclose(a[col],b[col],rtol=0,atol=1e-12)
    return weekly


def comparisons(weekly):
    rows=[]
    for fee,part in weekly.groupby('trade_bps'):
        panel=part.pivot(index='date',columns=['arm','rule'],values='net').sort_index()
        assert len(panel)==295 and panel.notna().all().all()
        for arm in ('native_plain','native_fixed5'):
            for rule in ('wide','full'):
                for control,control_rule in (('old_frozen','full'),('fixed50','fixed50')):
                    rows.append(dict(arm=arm,rule=rule,trade_bps=int(fee),control=control,control_rule=control_rule,
                        **paired(panel[arm,rule].to_numpy(),panel[control,control_rule].to_numpy())))
        for rule in ('wide','full'):
            rows.append(dict(arm='native_fixed5',rule=rule,trade_bps=int(fee),control='native_plain',control_rule=rule,
                **paired(panel['native_fixed5',rule].to_numpy(),panel['native_plain',rule].to_numpy())))
    assert len(rows)==20
    return pd.DataFrame(rows)


def display(frame,annual=False):
    columns=(['year'] if annual else [])+['arm','rule','trade_bps','cumulative' if annual else 'cagr','max_drawdown','sharpe','mean_turnover']
    shown=frame[columns].copy()
    for field in ('cagr','cumulative','max_drawdown','mean_turnover'):
        if field in shown:shown[field]=shown[field].map(lambda v:f'{100*v:.2f}%')
    shown.sharpe=shown.sharpe.map(lambda v:f'{v:.3f}')
    return shown.to_markdown(index=False)


def archive_completion(metrics):
    main=metrics.query('trade_bps==10 and rule=="full"').set_index('arm');a=main.loc['native_fixed5'];b=main.loc['old_frozen']
    result=f'固定5%新BCE全切换年化{100*a.cagr:.2f}%/MDD{100*a.max_drawdown:.2f}%/Sharpe{a.sharpe:.3f}/周均换手{100*a.mean_turnover:.2f}%；同选股旧冻结BCE为{100*b.cagr:.2f}%/{100*b.max_drawdown:.2f}%。'
    stamp=pd.Timestamp.now(tz='Asia/Shanghai').isoformat();metric_rel='outputs/p6_linear_native_bce_v1/metrics.csv'
    def tree_edit(text):
        graph=json.loads(text);nodes=[v for v in graph['nodes'] if v['id']=='p6-linear-native-bce'];assert len(nodes)==1
        node=nodes[0];node.update(status='complete',status_as_of=stamp)
        notes=node.get('notes',{})
        if not isinstance(notes,dict):notes={'原登记':notes}
        notes.update(结果=result,复现与边界='新P6线性五seed信号40/10名单和自有标签，三个e8编码器/六个旧式100步f10 BCE；最终2018回编码训练为样本内，非严格嵌套OOF。实际20/10下单不变。')
        node['notes']=notes;sources=node.setdefault('sources',[])
        for kind,path in (('report',RESULT_REL),('metrics',metric_rel)):
            if not any(item['path']==path for item in sources):sources.append(dict(kind=kind,path=path))
        node['effects']=[e for e in node.get('effects',[]) if e.get('source') not in (RESULT_REL,metric_rel)]
        for field,label,scale,unit in (('cagr','净CAGR',100,'%'),('max_drawdown','最大回撤',100,'%'),('sharpe','Sharpe',1,''),('mean_turnover','周均双边换手',100,'%')):
            node['effects'].append(dict(metric=label,condition='同新P6线性选股，295周10bp/8.35%，固定5%新BCE全切换对旧冻结BCE',unit=unit,
                candidate=float(a[field]*scale),control=float(b[field]*scale),delta=float((a[field]-b[field])*scale),source=metric_rel))
        graph['queue_as_of']=stamp
        return json.dumps(graph,ensure_ascii=False,indent=2)+'\n'
    update_text(ROOT/'docs/experiment_tree.json',tree_edit)
    def index_edit(text):
        lines=text.splitlines();positions=[i for i,line in enumerate(lines) if line.startswith('新P6线性原生BCE')];assert len(positions)==1
        lines[positions[0]]='新P6线性原生BCE（完成）：[协议](research_20261123_p6_linear_native_bce_protocol.md) · [逐年四指标与方向质量](research_20261123_p6_linear_native_bce_results.md)。'+result+'0/5%与宽档/全切换均保留；不将样本内BCE训练称为严格OOF。'
        return '\n'.join(lines)+'\n'
    update_text(ROOT/'docs/INDEX.md',index_edit)
    heading='## 2026-11-23 新P6线性原生BCE完成'
    def ledger_edit(text):
        entry=heading+'\n\n'+result+'六头600步、473/123/295日期固定，自有40/10监督与原20/10执行分列；新8政策2360周及1180周对照复现。[完整结果](research_20261123_p6_linear_native_bce_results.md)。\n'
        if heading not in text:return text.rstrip()+'\n\n'+entry
        start=text.index(heading);end=text.find('\n## ',start+len(heading))
        return text[:start]+entry+(text[end:] if end!=-1 else '')
    update_text(ROOT/'docs/experiment_ledger.md',ledger_edit)
    subprocess.run([sys.executable,str(ROOT/'scripts/render_experiment_tree.py')],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/render_experiment_tree.py'),'--check'],cwd=ROOT,check=True)


def publish():
    n.verify();prepared=n.read(OUT/'prepared_inputs.json');n.q.verify(prepared)
    lock=n.read(OUT/'validation_lock.json');assert len(lock['selections'])==6
    trace=pd.read_csv(OUT/'training_loss.csv');assert len(trace)==600
    for row in lock['selections']:
        chosen=trace.loc[trace.arm.eq(row['arm'])&trace.encoder_seed.eq(row['encoder_seed'])].sort_values('step')
        assert chosen.step.tolist()==list(range(1,101)) and int(chosen.loc[chosen.val_bce.idxmin(),'step'])==row['step']
        assert n.sha(row['path'])==lock['heads'][row['path']]
    signals=pd.read_csv(OUT/'signals.csv',parse_dates=['date']);test=signals.loc[signals.phase.eq('test')].set_index('date').reindex(n.phases()['test'])
    assert test[['native_plain','native_fixed5']].notna().all().all()
    weekly=replay_policies(test);metrics=[];years=[]
    for key,week in weekly.groupby(['arm','rule','trade_bps','borrow_annual'],sort=True):
        case=dict(zip(['arm','rule','trade_bps','borrow_annual'],key));metrics.append(dict(**case,**checked_stats(week)))
        for year,part in week.groupby(week.date.dt.year):years.append(dict(**case,year=int(year),partial_year=year==2026,**checked_stats(part)))
    metrics,years=pd.DataFrame(metrics),pd.DataFrame(years);assert (len(metrics),len(years))==(12,72)
    members=pd.read_csv(OUT/'member_logits.csv',parse_dates=['date']);quality=[]
    for (phase,arm,seed),part in members.groupby(['phase','arm','seed'],sort=True):
        quality.append(dict(phase=phase,arm=arm,seed=int(seed),ensemble=False,**diagnostic(part.logit,part.gap)))
    with np.load(OUT/'seed42_data.npz') as a:labels=dict(validation=a['vy'],test=a['hy'])
    for phase in ('validation','test'):
        part=signals.loc[signals.phase.eq(phase)].set_index('date').reindex(n.phases()[phase])
        for arm in ('native_plain','native_fixed5'):quality.append(dict(phase=phase,arm=arm,seed=-1,ensemble=True,**diagnostic(part[arm],labels[phase])))
    quality=pd.DataFrame(quality);assert len(quality)==16
    blocks=comparisons(weekly)
    weekly.to_parquet(OUT/'weekly.parquet',index=False)
    for name,table in dict(metrics=metrics,yearly=years,quality=quality,paired=blocks).items():table.to_csv(OUT/f'{name}.csv',index=False)
    frozen_signal=pd.read_csv(frozen.SIGNAL,parse_dates=['date']).set_index('date').reindex(n.phases()['test']).fixed_5
    changes=[dict(arm=arm,changed_vs_old_frozen=int(((test[arm]>0)!=(frozen_signal>0)).sum()),weeks=295) for arm in ('native_plain','native_fixed5')]
    pd.DataFrame(changes).to_csv(OUT/'direction_changes.csv',index=False)
    doc=ROOT/RESULT_REL
    paragraphs=['# 新P6线性名单与向量重新训练旧式BCE',
        '2026-11-23 Asia/Shanghai。complete。[冻结协议](research_20261123_p6_linear_native_bce_protocol.md)。',
        '## 结果',display(metrics.query('trade_bps==10')),
        '0/5%增强、宽档/全切换两规则全部预先登记；不能根据本表改选样本、头或配比。',
        '## 输入、监督与执行',
        '五seed新P6＋Muon＋SquaredReLU最终2018主干，按原分腿三轮raw-mu融合、完整截面float64 zscore与各自旧33维线性头排序，完整整数Borda平均。'
        '信号多Top40，增强Top50；空侧共同排除全Top50后集成取Bottom10/增强Bottom20。'
        '原精排候选100/50、.25残差及20/10边界不变。信号名单使用旧BCE前2018无限制/后2018上一季度资格和全已知正金额前40%；'
        '实际交易沿父现代资格和20/10名单，两者分开记录。',
        'BCE读取三个真实新P6 e8归一化final_norm 128维向量与side标记，不把不同编码器原始向量平均。'
        '最终2018编码器及最终精排头用于2001–2017训练名单/表示，属于旧法样本内训练，不是整个系统严格滚动OOF；'
        '精排头自己的2010/2014训练来源仍为原OOF，验证/测试不参与BCE梯度或标准化。',
        '日期固定473训练/123验证监督/295测试，不因新名单缺失标签删周。自有标签为40多与10空股票原simple收益均值之和加.08/52，'
        '缺失原标签记平，空侧标签尚未取空头PNL负号。61118随机流236启用周、每周最多3去重变体，'
        f'本次实际变体{prepared["variants"]}；周内基础.95、变体合计.05，非启用或无变体周基础1，总权重473。',
        '473基础训练样本拟合各编码器自己的129维均值/std+1e-6，0/5%共用；LegPool投影32/分腿均值与残差FFN，'
        'Adam .001、wd .01、100全批步，第11步起冻结投影；三个编码器各两头共600步，按123周验证最低BCE选步、平局早优。'
        '六头全锁后才生成测试预测；每增强组三个raw logit平均。',
        '实际执行仍为父新P6线性五seed集成L20/S10，宽档正多70%否则40%，全切换正全多否则全空。'
        '固定50/50对照用父LS50，旧冻结BCE全切换对照用父L20/S10。新8政策2360周、旧冻结/固定50对照1180周，总3540周；'
        '两费档10bp＋8.35%/30bp＋12%，2026非全年，年内MDD从1起、换手跨年连续。',
        '## 各头选择',pd.DataFrame(lock['selections'])[['arm','encoder_seed','step','val_bce','encoder_sha256']].to_markdown(index=False),
        '## 验证及测试方向质量',quality.to_markdown(index=False,floatfmt='.4f'),
        '验证最优成员BCE不等于集成BCE或交易收益最优；方向标签对应40/10信号篮子，与20/10实际交易收益不同。',
        '## 逐年收益、最大回撤、Sharpe与换手',display(years.query('trade_bps==10'),True),
        '## 压力费用',display(metrics.query('trade_bps==30')),
        '## 配对区间',blocks.to_markdown(index=False,floatfmt='.3f'),
        '同日期8周移动块5000次，单位bp/周；多次历史检验未作多重比较校正，不能从单点优势推出未读市场稳定收益。',
        '## 来源与验收',
        '完整源文件/冻结模型/三轮锁/原精排头/日期与旧训练器SHA见input_manifest.json；GPU全forward向量和hook预测不变核验见exports/*.json；'
        '信号基础/增强池名单见signal_baskets.csv，缺失标签见missing_returns.csv，模型与数据身份见prepared_inputs.json。'
        '600步训练及冻结断言、全六头锁、父两种对照逐列复现和独立指标公式通过，最终complete在实验树/INDEX/台账及render/check通过后提交。',
        '`python scripts/report_p6_linear_native_bce.py`。权重/原始向量仅本机；继承旧473标签筛选、样本内表示、幸存池、回溯行业/复权、券源/成交与估值代理限制。未实盘部署。']
    doc.write_text('\n\n'.join(paragraphs)+'\n',encoding='utf8')
    archive_completion(metrics);n.verify()
    files=[OUT/name for name in ('weekly.parquet','metrics.csv','yearly.csv','quality.csv','paired.csv','direction_changes.csv',
        'input_manifest.json','rule_lock.json','prepared_inputs.json','validation_lock.json','training_loss.csv','signals.csv','member_logits.csv')]+[doc]
    n.write(OUT/'complete.json',dict(status='complete',heads=6,steps=600,train=473,validation=123,test=295,
        new_weekly_rows=2360,control_weekly_rows=1180,weekly_rows=3540,metric_rows=12,yearly_rows=72,quality_rows=16,
        files={str(path):n.sha(path) for path in files},archive='stable tree/INDEX/ledger and render/check passed'))


def self_check():
    a=diagnostic(np.array([-2.,3.,-1.,2.]),np.array([-.1,.1,-.2,.3]));assert a['accuracy']==a['balanced_accuracy']==1.
    assert diagnostic(np.zeros(4),np.array([-.1,.1,-.2,.3]))['bce']==np.log(2)
    days=pd.date_range('2021-01-08',periods=295,freq='W-FRI');pieces=[]
    for fee,borrow in ((10,.0835),(30,.12)):
        for arm,rule in [('native_plain','wide'),('native_plain','full'),('native_fixed5','wide'),('native_fixed5','full'),('old_frozen','full'),('fixed50','fixed50')]:
            pieces.append(pd.DataFrame(dict(date=days,arm=arm,rule=rule,trade_bps=fee,borrow_annual=borrow,
                net=np.resize([.01,-.02,.005],len(days))+(.0001 if arm=='native_fixed5' else 0))))
    blocks=comparisons(pd.concat(pieces,ignore_index=True));assert len(blocks)==20
    np.testing.assert_allclose(blocks.query('arm=="native_fixed5" and control=="native_plain"').mean_delta_bps,1.,atol=1e-10)
    print('self-check passed: stable BCE, balanced accuracy and same-date paired policy direction',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=4):self_check() if args.self_check else publish()
