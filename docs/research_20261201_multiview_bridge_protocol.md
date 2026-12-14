# 冻结时序基座的多视图适配与周度方向桥接

记录ID：multiview-bridge-v1；2026-12-01 Asia/Shanghai；planned。用户授权设计合理架构、参考视觉多模态接法并训练比较。本批允许改读出架构，仍保留原473/123/295周、旧40/10名单和固定5%公共708变体。父批：[128投影结果](research_20261201_pretrained_old_bce128_review.md)、[取法与冻结诊断](research_20261201_pretrained_old_bce128_diagnosis.md)。

## 设计依据与范围

借鉴视觉多模态的三个接口原则，而不把股票转成K线图片：冻结大基座、非线性模态投影、少量学习查询汇聚；另以零初始化残差保留旧系统初始行为。[LLaVA官方GELU projector](https://github.com/haotian-liu/LLaVA/blob/main/llava/model/multimodal_projector/builder.py) · [BLIP-2原论文](https://proceedings.mlr.press/v202/li23q.html) · [Flamingo原论文](https://arxiv.org/abs/2204.14198)。本地实现是小型类比，不是复刻Q-Former或声称这些论文保证股票收益。Kronos/Chronos是同一价量信息的两种视图，不是独立的信息模态。

## 数据与编码

- 完整沿用父批473训练周2001-11-23至2017-12-15、123验证周2018-04-06至2020-12-18、295历史周2021-01-08至2026-10-09；旧40/10名单、原二值gap标签、缺失收益记零及固定708变体/原权重不变。禁止新筛日期、股票、标签或重抽样。
- 每股票周仅决策日及之前256交易日的原六通道窗口。逐文件验父批窗口/掩码/日历哈希，48,971股票周都保留；先前19,235复用窗口与29,736补窗口按原键连接。基座权重、revision和FP32与父批相同，不微调基座，不做PCA。
- Kronos保留两个512维token：最后历史context、按真实观测mask加权的历史context均值。沿原Kronos窗口归一化，不改变tokenizer或Transformer输入；均值不是只取最后一日。
- Chronos每通道保留两个768维token：真实观测patch权重的历史均值、masked forecast-query。六通道仍在同股票内部共享注意力，股票间不混组。query没有真实未来输入；REG不用作CLS。前缀/单条/顺序/CUDA一致性门必须通过。
- 30维尺度/质量旁路：Kronos实例归一化的六均值/六标准差（正数取log）；Chronos按observed计算的六loc/六scale（正数取log）；既有六尺度/质量摘要。官方loc/scale与本地统计在预检比较。旁路仅用473 base训练周的50股票拟合mu/sd+1e-6，clip[-5,5]；外部隐藏态不做PCA或额外全期统计。
- 原登记baseline三枚634增强冻结头分别生成对应seed的固定logit，作为残差臂的旁路；只用于已有任务，不重新选权重。新监督/增强仍统一708。其训练期logit不是OOF，残差结果仅作探索，不能声称无选择偏差。

## 小型桥接架构

每token：非仿射LayerNorm(D)→Linear(D,64)→GELU→Linear(64,128)→LayerNorm→dropout0.1。Kronos和Chronos各一套adapter；Chronos六通道共享adapter，另加六通道及两种摘要的type embedding，避免4608直接大投影。状态30→16→GELU→128另作token。

两腿分别用一个4头、每头32维的可学习query，对各视图内部的股票×token作softmax汇聚；没有大QKV矩阵。各视图先各自汇聚再等权平均，避免Chronos12个token淹没Kronos2个。LayerNorm后拼接两腿256维→32→GELU→dropout→1，非线性发生在逐股票池化之前；没有旧的128后立即线性32再冻结。query零初始化与均值池化初始函数相同。桥接全参数112,177，state-only连接11,697；原512/4608基座权重全部冻结。新adapter、query、后层持续训练100步。

原baseline残差臂：`logit = frozen_old_logit + 0.5*tanh(delta_raw)`；末输出层权重/偏置为0，因此初始逐位复现原baseline。只用一个零初始化出口，避免双零门导致梯度死锁。bound0.5及下面正则不按历史选。

## 预注册队列：8臂×3初始化=24新头2400逻辑更新

所有臂只做固定5%，seed42/43/44；不再扩大0%网格。

| 臂 | 内容与目的 |
| --- | --- |
| FREE_K | 复用原Kronos末状态、旧LegPool，只有新增128adapter不冻结；原proj仍f10，隔离新增投影的冻结门 |
| FREE_C | 同上，Chronos原末历史状态；前10步必须与父批同seed轨迹数值一致 |
| STATE | 只用30维状态token，不读外部embedding，检查尺度本身解释力 |
| FUSION | 新多视图、非线性adapter、状态token、学习query，全新方向头 |
| NO_STATE | 同FUSION参数与初始化，状态输入全零，检查状态信息增量 |
| MEAN | 同FUSION，query参数保留但使用固定均值池化，检查学习汇聚增量 |
| BASE_STATE | 原冻结baseline＋零初始化状态修正，隔离简单状态修正收益 |
| BASE_FUSION | 原冻结baseline＋零初始化完整视图修正，主组合增量候选 |

FREE两臂沿原Adam lr0.001/wd0.01、full-batch100步，不改标签/原proj f10；CPU4线程，首10步与父批CUDA FP32数值标准atol3e-5。新桥接臂AdamW lr3e-4/wd0.01，前5逻辑步线性warm-up，100步；微批64按原周权重累加到完整473分母后只更新一次，梯度clip1。残差两臂增加`0.1*sum(weight*delta²)/473`，其它臂只加权BCE。每步记录更新前训练目标、更新后123周验证BCE；只用BCE、不加正则验证选轮，最早并列。三原始logit均值、阈值0，不按历史调阈值或温度。

残差两臂预先把step0原冻结模型也列为验证候选：若100步未优于初始验证BCE，就选0步精确回退；仍完整执行100更新，初始BCE单独登记，不伪装成少训。其它臂仍选1至100。该回退只保护原函数与验证选择，不保证新的历史或未来收益更好。

全24头验证选择与权重SHA锁定后才输出新候选历史。沿父批同信号回放旧20/10、当前P6线性L20/S10，两费档10bp+8.35%券费、30bp+12%；满资本全多/全空、原交易代理。复用原old708/Kronos-f10/Chronos-f10及原634冻结baseline，原参考周账须复现。报告净CAGR/MDD/Sharpe/换手、概率质量、逐年/截至2025/2024-07后，以及同周8周块5000次区间和删最大1/3/5贡献周。多臂只作预登记历史描述，不按测试挑上线赢家。

## 耐久执行与验收

遵守[耐久政策](durable_execution_policy.md)：唯一集中worker、Windows计划任务独立宿主、冻结attempt `outputs/multiview_bridge_v1/attempts/a001/source`、绝对cwd/源码数据环境manifest、CPU/GPU资源分开。当前行业/soft-pool链不迁移不打断；新GPU任务仅以soft-pool状态作资源先后，成功/失败均不消费其产物；本批真实阶段依赖只接受done，否则BLOCKED。没有常驻本批supervisor。

CPU预检→尺度/名单/冻结baseline准备→CPU状态及FREE对照；GPU补编码→全臂CUDA门→桥接训练；全部训练done→验证锁→历史预测→回放/验收/归档。每个job单独有真实退出码、原子产物和显式依赖；每步checkpoint含模型/优化器/RNG/trace/best/冻结门状态；编码逐块原子提交。连续vs中断恢复在登记前作CPU配对；worker终止/系统宿主重启/活跃子进程接管、失败依赖和stale/PID复用用假任务验收，不用真实训练碰运气。

完成需24×100更新、每模型192块共384编码分块、两book完整周账、原参考逐字段复现、独立指标与费用复算；各job done、日志停止、相关进程退出与本批GPU锁释放一致。后续修复另attempt，不原地改冻结源码/manifest。源码、CLI、jobs和恢复命令由prepare写入本批manifest/jobs.json；主入口 `scripts/run_multiview_bridge.py prepare`，之后只由集中worker执行冻结副本。

所有历史已读；Kronos预训练截止2024-06，Chronos语料边界未知，继承固定股票池/回溯复权与券源/成交代理限制。结构修复不保证收益改善，本批没有未来独立确认，不自动改baseline或部署。完成本24头和验收即停止，不加模型/阈值/轮数网格。预计CPU准备/对照5–15分钟、编码20–60分钟、桥接训练10–40分钟、评分/回放5分钟，GPU排队另计，实测后更新。权重/行情大缓存仍仅本机。
