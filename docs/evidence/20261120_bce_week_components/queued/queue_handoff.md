# 主干删30/加46周与更新匹配：入队交接

2026-11-20，Asia/Shanghai，queued。[冻结协议](research_20261120_bce_week_components_protocol.md)。尚无本批正式GPU训练或绩效结果，完成状态以outputs/bce_week_components_v1/state.json、日志和complete.json为准。

## 注册对照

全部使用父批同一旧标签/有效性、特征/市场/覆盖mask/预处理、架构和seed42/43/44配对初始化。只拆日期集合与更新预算：

| 日期组 | 周数 | 常规8遍历总更新 | 常规第3轮更新 | 匹配总更新 | 匹配第3阶段更新 |
|---|---:|---:|---:|---:|---:|
| BASE原周 | 763 | 384 | 144 | 384 | 144 |
| DROP仅删旧30周 | 733 | 368 | 138 | 384 | 144 |
| ADD仅加新46周 | 809 | 408 | 153 | 384 | 144 |
| BOTH删加都做 | 779 | 392 | 147 | 384 | 144 |

匹配阶段不称完整epoch，两种预算各自八个注册端点用统一旧验证选best。保留原每遍历随机排列与末尾小batch，在同一梯度流上保存两套端点，不重新拼接批次。BASE复用已验收的父批OO；其它三日期各三seed新增9条轨迹，共3552次优化器更新，映射24套预算政策、48套表示，后接96个头各100步。不能把24套政策记录说成24次独立从头训练。

## 已核数据与CPU自检

已核日期763/733/809/779、原删30/新增46清单与每个seed的批次流；3×4种安排自检通过。CPU用小规模合成输入跑真实冻结训练器和实际损失，原生循环与分段循环在共同步数处的模型、EMA、优化器和torch随机状态逐位相同；这不是正式主干训练，也未占GPU。正式GPU还要检查验证调用不改随机状态/模型、BOTH-N八个自然轮权重复现父批NO，未通过就停止。

新增46周在固定旧口径下，**主收益和InfoNCE监督样本数都为0**，但当周有182–514只有效输入股票。故这些批次仍执行原行业暴露损失、AdamW/动量及EMA状态更新，不能称增加了46周收益监督。此发现只描述损失支持，不预判最终收益原因；正式对照保持所有原系数及mask不变。逐周数据见outputs/bce_week_components_v1/added_week_loss_support.csv。

## 后续自动流水线

先等待入队时已在前面的P6优化器、P系列线性、P4/P6空侧RankNet、128维裁判批次结束，再取共享GPU锁。当前状态见[实时state](../outputs/bce_week_components_v1/state.json)、[supervisor日志](../outputs/bce_week_components_v1/supervisor.log)、[PID](../outputs/bce_week_components_v1/supervisor.pid)。不改其它队列；磁盘不足3GiB时保留状态等待，不删除资产。

下游固定旧40/10输入名单与标签、473训练/原123验证/295测试、原第10步冻结BCE、0/固定5%及708变体，三seed平均logit，仍指导旧20/10。自动跑宽档/全多空、10/30bp及原券费，输出152指标44840周：年化、最差10%周、两腿、Sharpe/MDD、准确率/平衡准确率/BCE/Brier、实际20/10毛胜负、换向日期、费用及逐年。分别比较删、加、交互和同日期M−N，不线性拆CAGR。

源码/数据/计划/初始化签名见input_manifest.json及source_patch.json。启动或恢复：项目根设置PYTHONPATH=scripts;src，python -u scripts/run_bce_week_components.py --run；--check重做CPU与安排检查。已有supervisor.lock须先核活跃PID/日志，不启动重复进程或清理别人的锁。每个保存段包含完整恢复状态，已锁结果不覆盖。

本批预计5–9 GPU小时，前序排队另计，以日志为准。当前仅完成准备和CPU自检，尚无正式训练结论。测试历史已读，原数据、快照、权重及完整账本仅本机，未核异地备份；未部署或自动Git提交。
