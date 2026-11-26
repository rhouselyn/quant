# 行业预测至BCE检查点敏感性：会话累计结论

2026-11-21，Asia/Shanghai。已完成实验按各批锁/报告解释；新增逐更新细扫已入队，尚无新测试结果。不将历史不同日历、篮子或缺失契约数字合并排名。

## 当前判决

当前严格统一旧任务的295周对照中，旧三abl2000_base编码器原生best(3/2/6)，旧40/10输入标签、原473周训练、f10分腿均值BCE、固定5%指导旧20/10全切换，净年化51.41/31.97%、Sharpe1.613/1.126、周MDD27.90/28.73%。无增强50.01/30.91%。宽档固定5%30.48/13.40%，MDD15.39/24.68%。这是已读历史候选，不是独立确认的未来最优。固定5%只改变少数方向周、跨抽样种子不稳定，不足以确认比例最优。

## 会话做过什么

|阶段|已完成比较及结果|证据|
|---|---|---|
|行业预测/行业调权|行业均值/入选均值、MLP/注意力、宽度、softmax/计费优化、行业TopBottom及oracle。扩大MLP16至64未通过升格；计费优化可优于同信号忽略费用，但不必优于底仓或softmax。不能说MLP64稳定最好。|[行业宽度](research_20261117_industry_mlp_width_results.md)、[行业计费](research_20261117_industry_mlp_fee_results.md)、[早期总归档](research_20261118_bce_session_archive_results.md)|
|多空方向与仓位|连续/二值MLP、三档、softmax温度/上下限、全切换、显式成本和分腿下行风险。全切换历史收益强但承担回撤；连续MLP16计费对55/45优势区间跨零，不能说新复杂路线确定优于旧BCE。|[多空计费](research_20261117_longshort_cost_results.md)、[早期总归档](research_20261118_bce_session_archive_results.md)|
|训练泛化/扰动|滚动OOF、边界/池内抽样、扩大候选池、固定/每步随机、低比例、抽样seed及集成均做过；训练周/向量/标签未相同的早期比较不属纯增强实验。回到旧473周控制后5%仅改少数周，跨seed优势不稳。|[完整历史与实验链](research_20261118_bce_session_archive_results.md)|
|交易名单迁移|40/10监督可指导旧或P6的20/10实际交易；信号来源和执行篮子不同，旧信号套P6的高年化不是P6专训结果。283周47.34%不直接与295周表比较。|[完整历史与实验链](research_20261118_bce_session_archive_results.md)|
|输入与标签篮子|40/20、20/10原生信号及只换输入/标签、归一化和等价初始化；原生20/10显著退步，归一化只是其中因素，不能断言人数更贴近实际交易就更好。|[篮子](research_20261118_bce_basket_sizes_results.md)、[拆解](research_20261118_bce_input_label_results.md)、[等价初始化](research_20261119_bce_equiv_init_results.md)|
|编码器数量/来源|B0/P6三个真实seed、best/e3、融合名单与固定名单均做过。固定旧40/10名单标签、统一旧20/10执行，B0/P6新向量仍落后旧；只证明固定算法适配效果，不是信息量的严格排名。|[固定任务三向量](research_20261119_bce_old_roster_vectors_results.md)|
|冻结时点|f10/f30/不冻结：验证BCE改善未稳定改善净收益，不能归结新向量只是冻结太早。|[冻结54头](research_20261119_bce_freeze_steps_results.md)|
|B0主干选轮|固定e3换各seed原生best，固定5%全切换34.45/14.42%升至36.89/21.11%，仍落后旧51.41/31.97%；部分改善来自费用/暴露，不是更高平衡准确率。|[B0 best](research_20261119_bce_b0_best_results.md)|
|主干训练周×标签|同架构/seed/参数2×2重训，e3日期因素大于标签数值因素；best含验证选择路径和负交互，不能线性分摊CAGR。旧主干best逐张量复现，原旧BCE不是凭空跑出的高收益。|[2×2完整验收](research_20261120_bce_backbone_factor_acceptance_results.md)|
|删30/加46/匹配更新|四组763/733/809/779周、三seed、原生8遍及384更新，96头、152指标44840周完成并独立回放。仅删组138→144更新年化25.98/7.91升45.69/25.54，接近原44.22/23.85；删加固定144仍30.73/11.24。best删加匹配50.22/28.76，但高费回撤40.67%不如原28.73%。新增46周无主收益/InfoNCE监督。|[独立验收](research_20261121_bce_week_components_acceptance_results.md)|

早期53.23%、52.14/32.73%等数字属于原归档缺失处理/标签变体契约；当前统一缺失处理与任务基准为51.41/31.97%，不能混表声称变好了或退步了。各报告保留当时的协议和限制。

## 纠正与局限

此前283共同周依赖未来标签存在性筛日期，已补成295决策周并做账本审计；因此不能声称整个历史流程从来没有发现问题。后续固定任务批核对了所用股票/标签/归一化/头梯度/选步/费用及时间口径，但仍继承幸存池、回溯行业、样本内表征和重复使用验证/历史测试；不等同全量PIT或真实券源验收。

旧方向高收益对训练阶段敏感。6次主干更新即可大幅改变扣费年化，可能经表征变化、头归一化/拟合、验证选步及平均logit过0共同放大；当前不能认定唯一机制或稳定泛化。正确下一步是先看验证邻域曲线与方向稳定性，再锁定历史复检，不能按测试年化挑细扫赢家。

## 新队列

[逐更新协议](research_20261121_bce_local_updates_protocol.md)：132—156每次更新、四日期组三seed、600头、每组/增强按集成验证BCE选共同更新，八信号锁后才看测试。CPU真实训练器前缀复现通过；12条新增GPU轨迹1872更新尚未开始，排在P6 Muon线性五seed后。原BCE对照固定，宽档/全切换及10/30bp指标不变。

入口：PYTHONPATH=scripts;src，python scripts/run_bce_local_updates.py --mode run（已有supervisor不得重复启动）；CPU自检用PYTHONPATH=outputs/bce_local_updates_v1/source/src;scripts;src，python outputs/bce_local_updates_v1/source/scripts/run_bce_local_updates.py --mode check。状态outputs/bce_local_updates_v1/state.json；源码/数据/配置manifest冻结。细扫结果未出，不预判验证胜出点或测试收益。原始数据/权重/完整账本仅本机，未核异地备份；不自动Git提交。
