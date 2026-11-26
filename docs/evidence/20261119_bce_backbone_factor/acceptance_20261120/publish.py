"""Publish the complete acceptance without rewriting original locked evidence."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT=Path.cwd();OUT=ROOT/'outputs/bce_backbone_factor_v1';HERE=Path(__file__).resolve().parent
DOC=ROOT/'docs/research_20261120_bce_backbone_factor_acceptance_results.md'
EV=ROOT/'docs/evidence/20261119_bce_backbone_factor/acceptance_20261120'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def table(columns,rows):return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    verify=json.loads((HERE/'verification.json').read_text());assert verify['status']=='passed'
    m=pd.read_csv(OUT/'metrics.csv');a=pd.read_csv(HERE/'accuracy_and_magnitude.csv');c=pd.read_csv(OUT/'factorial_contrasts.csv');attr=pd.read_csv(HERE/'direction_cost_attribution.csv')
    entries=[]
    for policy in ('e3','best'):
        for letter,arm in zip('ABCD',('OO','NO','ON','NN')):
            for suffix in ('plain','fixed5'):
                label=f'{letter}·'+('第3轮' if policy=='e3' else 'best')+'·'+('无' if suffix=='plain' else '5%')
                if letter=='A' and policy=='best':label+='＝旧BCE'
                entries.append((label,f'{arm}{policy}_{suffix}_f10'))
    entries += [('当前B0·'+policy+'·'+('无' if suffix=='plain' else '5%'),f'ref{kind}_{suffix}') for kind,policy in [('e3','第3轮'),('best','原生best')] for suffix in ('plain','fixed5')]
    def pair(q,col,mult=1,digits=2):return '／'.join(f'{q.at[fee,col]*mult:.{digits}f}' for fee in (10,30))
    def performance(rule):
        rows=[]
        for label,arm in entries:
            q=m.loc[m.arm.eq(arm)&m.rule.eq(rule)].set_index('fee')
            rows.append([label,pair(q,'annual_calendar',100),pair(q,'worst10_avg',100),pair(q,'long_bp'),pair(q,'short_bp'),pair(q,'sharpe',digits=3),pair(q,'max_drawdown',100)])
        return table(['配置·增强','年化%','尾部%','多腿bp/周','空腿bp/周','夏普','回撤%'],rows)
    accuracy=[]
    for policy in ('e3','best'):
        for letter,arm in zip('ABCD',('OO','NO','ON','NN')):
            names=[f'{arm}{policy}_{suffix}_f10' for suffix in ('plain','fixed5')];q=a.set_index('arm')
            accuracy.append([letter+'·'+('第3轮' if policy=='e3' else 'best')+('＝旧BCE' if letter=='A' and policy=='best' else ''),*[ '／'.join(f'{q.at[name,col]*100:.2f}' for name in names) for col in ['accuracy40','balanced_accuracy40','accuracy20_gross']]])
    for kind,label in [('e3','当前B0·第3轮'),('best','当前B0·原生best')]:
        names=[f'ref{kind}_{suffix}' for suffix in ('plain','fixed5')];q=a.set_index('arm');accuracy.append([label,*['／'.join(f'{q.at[name,col]*100:.2f}' for name in names) for col in ['accuracy40','balanced_accuracy40','accuracy20_gross']]])
    atable=table(['信号','原40/10准确率% 无/5%','平衡准确率% 无/5%','实际20/10毛胜负命中% 无/5%'],accuracy)
    factors=[]
    for policy in ('e3','best'):
        for suffix in ('plain','fixed5'):
            q=c.loc[c.policy.eq(policy)&c.suffix.eq(suffix)&c.rule.eq('full')].set_index(['fee','contrast']);values=[]
            for contrast in ('weeks_given_old_labels','labels_given_old_weeks','interaction_weekly_mean'):
                values.append('／'.join(f"{q.at[(fee,contrast),'mean_delta_bps']:.2f}" for fee in (10,30)))
            total=['／'.join(f"{sum(q.at[(fee,k),'mean_delta_bps'] for k in ('weeks_given_old_labels','labels_given_old_weeks','interaction_weekly_mean')):.2f}" for fee in (10,30))]
            factors.append([policy,'无' if suffix=='plain' else '5%',*values,*total])
    ftable=table(['checkpoint','增强','换周 B−A','换标签 C−A','交互 D−B−C+A','合计 D−A'],factors)
    gross=[]
    for suffix in ('plain','fixed5'):
        q=attr.loc[attr.arm.eq(f'NNbest_{suffix}_f10')&attr.rule.eq('full')].set_index('fee')
        gross.append(['无' if suffix=='plain' else '5%',pair(q,'gross_delta_bp'),pair(q,'mean_exposure_bp'),pair(q,'timing_covariance_bp'),pair(q,'extra_trading_bp'),pair(q,'extra_borrow_bp'),pair(q,'net_delta_bp')])
    gtable=table(['增强','毛差','其中平均暴露项','其中择时协方差项','多付交易费','多付券费','净差'],gross)
    crossed=int(((c.mean_lo_bps<=0)&(c.mean_hi_bps>=0)).sum())
    model=pd.read_csv(OUT/'backbone_identities.csv');rounds=[]
    for arm,letter in zip(('OO','NO','ON','NN'),'ABCD'):
        q=model.loc[model.arm.eq(arm)].set_index('seed');rounds.append([letter,*[int(q.at[seed,'best_epoch']) for seed in (42,43,44)]])
    roundstable=table(['组','seed42','seed43','seed44'],rounds)
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    text=f'''# 主干训练周×标签口径2×2：完整验收与原因分解

{now}，complete。[预注册协议](research_20261119_bce_backbone_factor_protocol.md)、[原始自动结果](research_20261119_bce_backbone_factor_results.md)、[本次验收证据](evidence/20261119_bce_backbone_factor/acceptance_20261120/README.md)。原完整批于2026-11-20 04:50完成，12主干96轮、48头4800步、88指标25960周；本次不新训、不重选、不改原始结果或complete锁。

## 结论

**本次收益最好的仍是全旧主干、统一验证best、旧40/10 BCE固定5%，指导旧20/10。** 全切换10/30bp净复合年化51.41%/31.97%、回撤27.90%/28.73%、Sharpe1.613/1.126；宽档30.48%/13.40%、回撤15.39%/24.68%、Sharpe1.843/.910。这是本次历史配置比较，不是未来收益保证或每项风险指标都最优。

全旧三主干从头重训的best3/2/6与历史abl2000_base三个best逐张量误差均0，六个配比头的两条方向及2360条旧周账本逐位复现。因此在已核对路径内，旧高收益不是由于本轮漏训主干、错接另一套权重或费用记账不一致。仍未证明全量PIT、幸存池或历史策略选择不存在偏差。

固定同第3轮时，只换训练日期是最大的单项历史退步：无增强全切换年化44.22/23.85→36.44/16.49%，只换标签43.37/23.10%，两者都换30.96/10.14%。统一验证best后，单独换周44.43/23.51%、换标签44.10/22.99%、两者都换32.72/12.80%，相对全旧50.01/30.91%均下降。标签与选轮的联动及两因素负交互不可忽略，不能归为单一标签数值原因。

## 四组、固定口径与best

A=OO旧763周/旧标签；B=NO新779周/旧标签；C=ON旧763周/新标签；D=NN新779周/新标签。架构、种子配对、特征/市场输入、旧覆盖mask、预处理、优化器/损失和8轮预算均相同；主标签因素包含收益值、原生有效性及成熟规则。主分析同第3轮，次分析按共同旧2018—2020验证多头净Sharpe及同成熟滞后选best，不以测试挑政策。统一best选中轮次如下（不是BCE小头更新步数）：

{roundstable}

下游旧40/10输入名单/标签、473训练/123验证/295测试、原f10冻结BCE、无增强/236周启用且变体合计5%/708固定变体、旧20/10实际下单都固定。各自训练坐标仅在473基础周拟合mu/std，同一算法但不强制不同表示有相同统计。三seed分别训头后平均logit。完整48头选步见原selected_steps.csv，部分仍在第10步前选中，未改冻结规则。

当前B0参考是已锁旧任务下原B0第3轮及各自原生best1/6/3，其原生验证窗口/覆盖与本批共同旧输入设置不同。因此D不是原生B0完整管道复刻，不能把两因素实验外推成解释原生B0所有差距。A-best与原旧BCE逐周相同，以下不重复列refold两行。

## 全多/全空：完整表

每格**10bp/30bp**，包含8.35%/12%年券费；年化/尾部/回撤为百分比，两腿为总NAV净bp/周。最差10%=最差30周净均值；复合年化按2021-01-11至2026-10-19持有日历，回撤为周估值，Sharpe周频sqrt(52)。两腿贡献不可直接相加当复合年化。第3轮、best、无增强/5%均完整列示。

{performance('full')}

## 宽档：多头40%/70%

{performance('wide')}

## 准确率：两种目标须分开

以下每格**无增强/固定5%**，不随费用或宽档/全切换改变。原监督是1[旧Top40平均simple收益+旧Bottom10平均simple收益+.08/52>0]；平衡准确率为多/空两类召回率均值。实际20/10毛胜负是满额多腿L与满额空腿S谁更高，未含换向交易费/券费，不是扣费oracle。40/10监督与20/10下单是迁移，不可把两种准确率混称。

{atable}

原40/10测试正例166/295，全程判多准确率56.27%；每个信号BCE/Brier/三阶段原值见all_metrics_with_accuracy.csv及原prediction_diagnostics.csv。例：D第3轮无增强的平衡准确率55.66%高于A第3轮54.71%，但实际20/10毛胜负命中51.86%低于A的54.58%，净年化也更低。普通分类准确率不是收益的单调函数，还涉及篮子迁移、错判幅度与费用。

## 换周、换标签和交互的数学分解

对同checkpoint、同增强、同执行规则/费用的逐周净收益R，定义

δW=mean(RB−RA)，δY=mean(RC−RA)，δI=mean(RD−RB−RC+RA)。

则mean(RD−RA)=δW+δY+δI。以下是**全切换净bp/周，10/30bp**，不是CAGR百分点归因：

{ftable}

固定第3轮：无增强直接换周约−10.72/−11.84bp/周、直接换标签−1.16/−1.19，交互−6.07/−8.96；固定5%同样是日期因素大于标签直接因素。统一best：标签影响变大，原因包含训练导致所选轮次改变。C的best由A的3/2/6变为3/5/3；无增强10bp标签效应在e3为−1.16、best为−7.05，其差−5.89bp是选轮路径的条件桥接。它不是额外独立标签实验，也不能把CAGR百分点机械相加。详见checkpoint_selection_bridge.csv。

新779周不是旧763周简单加16周：两者共同733周，删除旧30周、加入新46周。B的46周没有有效旧主收益监督，仍按原输入规则参加可用的InfoNCE/暴露训练。A/B主监督股票周233586/228465，辅助股票周210740/206125；C/D主监督229333/236766。有效支持、日期构成及每轮48/49个batch一起属于注册日期因素，不能称“样本更多自然应更好”。共同有效股票周内收益数值>1e−6的改变仅77/74处，因此标签效应不能简单说成大量收益幅度换了；标签有效性mask也是处理的一部分。尚未单独隔离删30周、加46周、数值与mask四个子因素。

两因素交互为负点估计，说明在本次训练算法/集成/阈值下，合并改动的效果不是两个单改的线性叠加。平均logit过0、持仓状态和验证选轮均可产生非线性；不把会计交互当唯一经济机制。

80项均值主效应/交互的8周移动块5000次95%区间中，{crossed}/80跨0，且未校正多重比较。例如e3无增强/10bp，换周−10.72区间[−29.01,6.61]、标签−1.16区间[−10.02,5.63]、交互−6.07区间[−32.20,20.71]。这里是已读历史的可复现原因线索，不是已确认未来显著因果效应。

## 差距主要是毛收益，还是费用与平均仓位

恢复共同旧20/10执行账本的满额L、S，dw为新减旧判多指示差。全切换毛差逐周=dw*(L−S)，宽档为.3*dw*(L−S)；净差再减交易/券费。平均毛差分成mean(dw)*mean(L−S)与cov(dw,L−S)，后者说明方向切换是否对上收益幅度，并非因果alpha证明。

以下D-best减A-best（即原旧BCE），**bp/周，10/30bp**。毛差内两项相加等于毛差；交易/券费正号表示多付：

{gtable}

无增强总毛损失18.24bp/周中，约3.00来自平均暴露项、15.23来自择时协方差项，再多付交易/券费4.85/9.95，净差23.09/28.19。固定5%毛差22.59，约3.00平均暴露、19.59择时，费用再损失4.83/9.88。故这批差距主要在方向选择对应的毛收益幅度，费用进一步放大；只调整平均多空比例或看准确率不能解释全部。

## 验收证据与原始记录保护

原complete的6项artifact哈希、59输入/21冻结源码及27份原证据复制件校验通过；12主干各8轮、同seed初始化、日期完整消费、主监督计数与原始有效mask、优化器/EMA/恢复状态、统一验证argmax及best/对应epoch张量一致。全旧三best与历史权重逐张量误差0。48头选步/统计/原标签及708增强权重与原参考逐位一致、投影冻结、选中验证BCE及三头平均logit复算通过；复算用原4线程，记录的CSV logit小数误差<1e−7且方向逐位相同。

88绩效由25960条周账本重新计算，净收益等于两腿之和，参考7080周的净/毛/交易/券费/换手及两腿均复现；原旧BCE2360周完全相同。66个三阶段分类诊断与80个交互/主效应的点估计及尾部差复算。72项完整580股票forward原证据及模型/头原锁保留。独立脚本位于outputs/bce_backbone_factor_v1/acceptance_20261120/audit.py；本页由同目录publish.py从机器产物生成，不修改训练、测试选模或已发布原账本。

原队列因磁盘不足于11-19 23:39在6/12主干后停止；11-20恢复时保留原状态并核验，续跑不变更数据/源码/预算，04:50全批完成。[恢复证据](evidence/20261119_bce_backbone_factor/recovery_20261120/README.md)和原始日志保留。本批无剩余训练或验收任务，不修改其它活跃GPU队列。

测试历史已反复读取，三seed不是独立市场样本。仍继承样本内主干表示/名单、原473周完整标签选择、幸存池/回溯行业/数据修订、记平/代理成交及券源未知；未全量PIT或真实可借券验证。数据、权重和完整恢复资产仅本机，未核实异地备份；轻量证据不等于全量持久归档。未部署或自动Git提交。
'''
    DOC.write_text(text,encoding='utf8')
    (HERE/'final_tables.md').write_text('全切换\n\n'+performance('full')+'\n\n宽档\n\n'+performance('wide')+'\n\n准确率（无/5%）\n\n'+atable+'\n\n因素（净bp/周10/30bp）\n\n'+ftable,encoding='utf8')
    EV.mkdir(parents=True,exist_ok=True);files=[(p,p.name) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.csv','.json','.md')]+[(DOC,'acceptance_report.md')]
    copies=[]
    for p,name in files:
        dest=EV/name;shutil.copyfile(p,dest);assert sha(dest)==sha(p);copies.append(dict(source=str(p.relative_to(ROOT)),copy=name,bytes=p.stat().st_size,sha256=sha(p)))
    (EV/'manifest.json').write_text(json.dumps(copies,ensure_ascii=False,indent=2),encoding='utf8')
    (EV/'README.md').write_text(f'# 2026-11-20 主干2×2完整验收\n\n{now}，passed。[验收与全表](../../../research_20261120_bce_backbone_factor_acceptance_results.md)。原锁定批次未改动；{len(copies)}份独立验收/归因/准确率和报告复制件，manifest SHA256 `{sha(EV/"manifest.json")}`。原始数据、权重及完整账本仅本机，未核异地备份。\n',encoding='utf8')
    print('Published',DOC,'copies',len(copies),'manifest',sha(EV/'manifest.json'),flush=True)


if __name__=='__main__':main()
