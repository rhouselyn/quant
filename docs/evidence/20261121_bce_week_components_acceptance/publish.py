"""Archive the acceptance separately from the immutable auto-published batch."""
from pathlib import Path
import hashlib
import json
import shutil
from datetime import datetime,timezone,timedelta
import pandas as pd

ROOT=Path.cwd();OUT=ROOT/'outputs/bce_week_components_v1';HERE=Path(__file__).resolve().parent
REPORT=ROOT/'docs/research_20261121_bce_week_components_acceptance_results.md'
EVIDENCE=ROOT/'docs/evidence/20261121_bce_week_components_acceptance'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(d):
    return '\n'.join(['| '+' | '.join(d.columns)+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(map(str,row))+' |' for row in d.itertuples(index=False,name=None)])
def main():
    verification=json.loads((HERE/'verification.json').read_text());assert verification['independent_stock_replay_rows']==44840
    m=pd.read_csv(HERE/'all_metrics_with_accuracy.csv'); points=pd.read_csv(OUT/'selected_backbone_checkpoints.csv',keep_default_na=False)
    kinds=dict(B='原763',D='删30→733',A='加46→809',C='删加→779')
    def full_table(budget,rule):
        rows=[]
        for policy in ('e3','best'):
            for case in ('B','D','A','C'):
                for suffix in ('plain','fixed5'):
                    arm=f'{budget}{case}{policy}_{suffix}_f10';q=m.loc[m.arm.eq(arm)&m.rule.eq(rule)].set_index('fee')
                    pair=lambda col,scale=1,digits=2:' / '.join(f'{q.at[f,col]*scale:.{digits}f}' for f in (10,30))
                    rows.append({'日期/检查点/增强':f'{kinds[case]}/{"3" if policy=="e3" else "best"}/{"0" if suffix=="plain" else "5%"}', '净复合年化%':pair('annual_calendar',100),'最差10%周%':pair('worst10_avg',100),'多腿净bp/周':pair('long_bp'),'空腿净bp/周':pair('short_bp'),'Sharpe':pair('sharpe',digits=3),'MDD%':pair('max_drawdown',100),'40/10准确率%':f'{q.at[10,"accuracy"]*100:.2f}'})
        return table(pd.DataFrame(rows))
    selections=[]
    for case in ('NB','ND','NA','NC','MB','MD','MA','MC'):
        q=points.loc[points.case.eq(case)&points.policy.eq('best')].sort_values('seed')
        selections.append({'日期组':kinds[case[1]],'预算':'原生8遍' if case[0]=='N' else '匹配384更新','seed42/43/44选中轮或阶段':' / '.join(map(str,q.phase)),'相应更新':' / '.join(map(str,q.updates))})
    pd.DataFrame(selections).to_csv(HERE/'best_checkpoint_summary.csv',index=False)
    contrasts=pd.read_csv(OUT/'contrasts.csv'); focus=contrasts.loc[contrasts.rule.eq('full')&contrasts.suffix.eq('plain')]
    focus.to_csv(HERE/'unaugmented_full_contrasts.csv',index=False)
    evidence_files=[(p,p.name) for p in HERE.iterdir() if p.suffix in ('.py','.csv','.json')]
    evidence_files += [(p,p.parent.name+'_'+p.name) for p in (OUT/'trajectories').glob('*/trajectory_complete.json')]
    evidence_files += [(p,p.parent.name+'_'+p.name) for p in (OUT/'trajectories').glob('*/parent_native_reproduction.csv')]
    evidence_files += [(OUT/'added_week_loss_support.csv','added_week_loss_support.csv')]
    assert not (EVIDENCE/'manifest.json').exists(),'Never overwrite published acceptance evidence'
    EVIDENCE.mkdir(parents=True,exist_ok=True);copies=[]
    for p,name in evidence_files:
        target=EVIDENCE/name;shutil.copyfile(p,target);assert sha(p)==sha(target)
        copies.append(dict(source=str(p.relative_to(ROOT)).replace('\\','/'),copy=name,sha256=sha(target),bytes=target.stat().st_size))
    (EVIDENCE/'manifest.json').write_text(json.dumps(copies,ensure_ascii=False,indent=2),encoding='utf8');digest=sha(EVIDENCE/'manifest.json')
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    REPORT.write_text(f'''# 主干删30周、加46周与更新次数匹配：独立完整验收

{now}，complete。协议：[原冻结协议](research_20261120_bce_week_components_protocol.md)；原自动报告：[64组主要对照及参考](research_20261120_bce_week_components_results.md)。本次只读复核既有训练与测试，不重训、不改变选择锁，不覆盖原发布证据。测试为已读历史探索复检。

## 结论

不能把差距概括成“训练周少了”或“更新次数不同”中的一个原因。固定第3轮的仅删30周退步主要体现训练阶段敏感：无增强全切换从原生138更新的25.98%/7.91%，改成144更新后45.69%/25.54%，接近原763周144更新的44.22%/23.85%。同一733周数据、相同初始化/批次前缀，只把所用检查点从138推进至144更新，足以反转大部分表观差距；这排除“删掉的30周本身必然有巨大预测价值”的解释。匹配后与原763周不严格等价，也不证明周组成没有作用。

仅加46周在固定144更新下45.40%/25.10%，相对原44.22%/23.85%没有明确稳定优势；新46周主收益和InfoNCE监督均0，只加入有输入的暴露约束及优化器/EMA更新，不能称增加46周收益学习。更换日期还会改变每遍历排列、batch组成和有效监督频率。删加共同发生时，固定144更新仍30.73%/11.24%，不能仅靠统一更新次数消除；删/加存在非线性交互，且固定阶段与验证选模产生不同结论。

验证best下，删加组无增强匹配更新达到50.22%/28.76%，原50.01%/30.91%；10bp接近但30bp更差，30bp回撤40.67%对28.73%。这一比较还包含候选检查点网格/验证选轮的变化，不能全归因于384与392总更新差异。原生best seed42/43/44为2/2/4，匹配为2/2/6。匹配预算只固定候选端点/更新数，不固定每日期出现频率或短batch位置，也不固定最终验证选中的更新数。

本批没有支持替换原旧BCE：旧763周三seed验证best、固定5%、指导旧20/10全切换仍为51.41%/31.97%年化，Sharpe1.613/1.126、回撤27.90%/28.73%；宽档30.48%/13.40%、Sharpe1.843/.910、回撤15.39%/24.68%。5%增强效应依表征和训练阶段改变，不能断言普遍改善。

## 实际执行与口径

9条新增真实GPU轨迹：删/加/删加各seed42/43/44，共3552次更新。BASE复用已验收父批OO；原生删加24个主干检查点逐张量复现父批NO。24预算政策、48表示、96头各100步全部本批训练，9600条损失；152指标、44,840周。不能称24次独立主干训练。

|日期组|主干周数|原生8遍总更新|原生第3轮|匹配总更新|匹配第3阶段|
|---|---:|---:|---:|---:|---:|
|原BASE|763|384|144|384|144|
|仅删30|733|368|138|384|144|
|仅加46|809|408|153|384|144|
|删加|779|392|147|384|144|

匹配第3阶段是144更新，不是3次完整遍历；固定早期检查点不受后来是否走满8遍影响。best均从各自8个注册端点按同一旧主干验证净多头Sharpe选，未用测试选轮。下游头仍按原验证BCE选步；全100步实际跑完，但96头中26个最终选中步≤10。没有为改善测试修改冻结时点或延长训练。

下游共同旧40/10名单及标签，473训练周（2001-11-23至2017-12-15）、123有效验证周（2018-04-06至2020-12-18）、295测试决策周（2021-01-08至2026-10-09），计划执行2021-01-11至2026-10-19。旧三seed主干为同一原架构；没有换P6。标准化各表征仅由训练输入拟合。原LegPool BCE、第10步后冻结投影、每头验证最低BCE，三头平均原logit以0判多空。固定5%为236/473周启用，原名单损失.95、每周三份固定变体损失合计.05，其余周不增强，708变体；不增加优化步数。

实际下单固定旧Top20/Bottom10，行业/名单均未改。宽档信号多时70%多/30%空，信号空时40%多/60%空；全切换为100%多或100%空。全切换不代表同时100%多加100%空。仍按已冻结可入场规则留现金。10/30bp是单边交易费，另含8.35%/12%年化券费，按持有天数计提；同一资本分母、持仓净值漂移、换手和执行代理。年化以实际日历5.769年复合；最差10%为最差30周净收益均值；MDD为周估值净值最大回撤，不是日内回撤。两腿是对整体资本的净收益贡献bp/周，含各腿交易费及空腿券费，不是单腿独立复合年化。

## 常规8遍历：全多空

以下每格10bp / 30bp。准确率为原40/10监督方向，和实际20/10交易胜负不同。

{full_table('N','full')}

## 常规8遍历：宽档

{full_table('N','wide')}

## 匹配384更新：全多空

{full_table('M','full')}

## 匹配384更新：宽档

{full_table('M','wide')}

## 验证best与准确率解释

{table(pd.DataFrame(selections))}

原best无增强40/10准确率58.98%、平衡准确率55.78%，实际20/10毛胜负准确率56.95%；原best固定5%为58.64%、55.48%、56.61%。增强净收益提高但命中率略降，说明错对幅度和费用路径不可忽略。仅删组无增强固定3原生/匹配准确率54.24%/55.59%，而全切换净收益差较大，不能用几个百分点分类准确率直接解释全部收益。完整152组含准确率/平衡准确率/BCE/Brier和实际20/10胜负见[合并指标](../outputs/bce_week_components_v1/acceptance_20261121/all_metrics_with_accuracy.csv)，所有96头选步见原selected_steps.csv。

## 同周分解：哪些解释有证据

以无增强全切换为例，同周净收益的差可线性分解，CAGR百分点不能。删组从原生138到匹配144更新，毛贡献+27.08bp/周；10bp交易费下降.40bp、券费下降.57bp，合计净+28.05bp/周；30bp净+29.10bp/周。8周移动块5000次95%区间分别[9.24,51.34]、[9.89,53.02]。这说明该早期阶段的改善主要来自方向收益路径，费用节省较小，不是单纯省交易费。

无增强固定144更新时，相对BASE的删/加/共同净差分别+1.92/+1.77/−18.53bp/周（10bp）；30bp为+2.57/+2.12/−20.27。交互定义Δ=R_删加−R_删−R_加+R_原，分别−22.21/−24.96bp/周。负交互在这个固定阶段较大，但95%区间仍跨0，不能宣布已确定经济机制。固定5%也同向：−20.89/−23.51bp/周。

best匹配无增强删加相对BASE，毛收益+3.57bp/周，额外交易费1.37/4.11bp，额外券费1.74/2.51bp；净+.46/−3.05bp/周。因此10bp年化几乎一样，30bp更差，不能称预测信号全面更好。其净差95%区间分别[−21.12,23.28]、[−25.41,20.68]，本批不足以确定替换旧基准。

192个预注册同周均值对比中24个未经多重校正的区间排除0，其余168个含16个BASE两预算完全相等对照。多个费用/规则/seed不构成独立市场证据；不按测试赢家重选预算或检查点。当前结论是：**早期仅删组的巨大退步主要由所用更新阶段造成；完整新日期组相对旧组的差距同时涉及日期组成/批次顺序、训练阶段和验证选择，不能归结为纯周数或纯总更新次数。**

## 验收、证据与边界

核对140个输入哈希、24个冻结源码哈希、31份原发布副本；重新生成9条批次计划，核验完整恢复点实际优化器步数、初始化、日期集合、原标签身份；48表示缓存及选中检查点哈希、192主干验证候选、96头最低验证选步/训练统计/投影冻结，重算全部训练/验证/测试成员logit和三头平均。114组概率诊断、152组财务指标和192同周均值已复算。

另从原股票分数、事前选股及可入场字段独立重建295周Top20/Bottom10，重新计算152组漂移持仓/两腿费用/券费/净收益44,840条；与原账本误差≤1e−12。旧BCE及当前B0参考7080周、BASE与删加原生父批账本均复现。192均值区间从冻结bootstrap seed和8周连续块重新计算一致。原NA日期组代码读取CSV时须keep_default_na=False，避免Pandas把NA当缺失；JSON锁和arm均无此歧义，未影响原训练或收益。

复现命令（项目根，PYTHONPATH=scripts;src）：python outputs/bce_week_components_v1/acceptance_20261121/audit.py；python outputs/bce_week_components_v1/acceptance_20261121/replay_audit.py。验收新增原件在outputs/.../acceptance_20261121；[版本化证据](evidence/20261121_bce_week_components_acceptance/README.md)保存{len(copies)}份文件，manifest SHA256 `{digest}`。原锁/主报告/完整账本未改；源码/表格/核对证据纳入仓库可版本化路径，未自动Git提交。

本批无待跑任务，后续其它GPU队列独立运行。未做新训练或扩大实验；未做日内回撤、独立未来、全量PIT或账户真实券源验证。仍继承样本内主干表示、旧有效性日历筛选、幸存池/回溯行业及代理成交限制；原数据、权重和完整账本仅本机，未核异地备份。
''',encoding='utf8')
    (EVIDENCE/'README.md').write_text(f'# 日期/更新匹配独立验收证据\n\n[完整验收](../../{REPORT.name})。{len(copies)}份副本逐字节核对。manifest SHA256 `{digest}`。原数据/权重/完整账本仅本机，未核异地备份；未自动Git提交。\n',encoding='utf8')
    treepath=ROOT/'docs/experiment_tree.json';tree=json.loads(treepath.read_text(encoding='utf8'));node=next(n for n in tree['nodes'] if n['id']=='bce-week-components')
    node['status']='complete';node['status_as_of']=now;node['notes']['独立验收']='152组/44840周独立股票选取、漂移/费用回放通过；仅删组固定3由138推进144更新大幅恢复，但共同日期与best仍有交互/选择路径，旧best固定5%未被全面超过。'
    for kind,path in [('report',str(REPORT.relative_to(ROOT)).replace('\\','/')),('archive',str((EVIDENCE/'README.md').relative_to(ROOT)).replace('\\','/'))]:
        if not any(s['path']==path for s in node['sources']):node['sources'].append(dict(kind=kind,path=path))
    treepath.write_text(json.dumps(tree,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    index=ROOT/'docs/INDEX.md';text=index.read_text(encoding='utf8');line='主干删30/加46周与更新匹配（2026-11-21完成验收）：[冻结协议](research_20261120_bce_week_components_protocol.md) · [原完整结果](research_20261120_bce_week_components_results.md) · [独立验收与归因](research_20261121_bce_week_components_acceptance_results.md)。9轨迹96头、152组44840周独立回放通过；仅删组138→144更新使固定3全切换年化25.98/7.91%恢复45.69/25.54%，但共同日期和best仍受交互/选轮影响，旧best固定5%未被全面超过。'
    index.write_text('\n'.join(line if v.startswith('主干删30/加46周与更新匹配') else v for v in text.splitlines())+'\n',encoding='utf8')
    with (ROOT/'docs/experiment_ledger.md').open('a',encoding='utf8') as f:f.write('\n2026-11-21 主干日期/更新匹配独立验收：[全64组及归因](research_20261121_bce_week_components_acceptance_results.md)。140输入/24源码/96头/152组44840周独立股票回放通过；仅删组固定3的退步随138→144更新基本消除，best与删加组仍有阶段/交互/选择路径，不能纯归因周数或总更新；原best固定5%仍51.41/31.97%年化。\n')
    lessons=ROOT/'docs/research_lessons.md';text=lessons.read_text(encoding='utf8');marker='## 4. 数据质量是一组可验收条件\n'
    paragraph='\n统一总更新还须区分固定早期更新端点与验证best：仅删30周的第3原生轮为138更新，推进到144后下游收益大幅恢复；这不证明完整日期组成无效，也不能把best差额全归因最终384/392更新。匹配8个更新阶段会改变候选网格、验证选中阶段和日期访问频率；新增日期无主收益/InfoNCE监督时须明确仍存在暴露约束和状态更新。用同周收益拆差及交互，不线性分摊CAGR，也不把分类命中率变化当收益幅度。证据：[日期与更新次数独立验收](research_20261121_bce_week_components_acceptance_results.md)。\n'
    assert marker in text;lessons.write_text(text.replace(marker,marker+paragraph,1),encoding='utf8')
    print(json.dumps(dict(report=str(REPORT),evidence_files=len(copies),manifest_sha256=digest),ensure_ascii=False))

if __name__=='__main__':main()
