# 把视觉多模态的桥接原则用于周度多空

2026-12-01 Asia/Shanghai。实现与24头训练已授权；以[冻结协议](research_20261201_multiview_bridge_protocol.md)和[实际状态](research_20261201_multiview_bridge_status.md)为准。本设计解决已识别的接口/优化问题，不预先保证历史或未来收益提升。

参考公开视觉多模态的连接方式：LLaVA的非线性projector、BLIP-2的学习query、Flamingo的保留原函数后逐步引入新视图；较新的Qwen3-VL也明确区分视觉编码、merger与语言主干，并使用多级视觉特征。这里借用“保留token、非线性适配、任务查询读取”的原则，没有接入视觉模型、没有把价格转成图片，也没有复刻完整Q-Former/DeepStack。

来源：[LLaVA官方projector](https://github.com/haotian-liu/LLaVA/blob/main/llava/model/multimodal_projector/builder.py)、[BLIP-2原论文](https://proceedings.mlr.press/v202/li23q.html)、[Flamingo原论文](https://arxiv.org/abs/2204.14198)、[Qwen3-VL官方仓库](https://github.com/QwenLM/Qwen3-VL)。

```mermaid
flowchart LR
    W[每只股票256日六通道] --> K[冻结Kronos]
    W --> C[冻结Chronos]
    W --> S[实例loc/scale及质量摘要]
    K --> KT[末历史状态＋历史均值]
    C --> CT[六通道各历史均值＋预测query]
    KT --> KA[共享非线性128适配]
    CT --> CA[六通道共享非线性128适配]
    S --> SA[30维状态旁路]
    KA --> Q[分腿学习query读取各视图]
    CA --> Q
    SA --> Q
    Q --> H[两腿128维汇聚→方向读出]
    H --> N[独立新logit]
    H --> D[有界修正delta]
    O[原冻结BCE logit] --> P[原logit＋delta]
    D --> P
```

| 原问题 | 实际处理 | 能保证什么 |
| --- | --- | --- |
| 只取一个隐藏状态 | K保留末状态与历史汇总；C保留历史汇总与forecast-query | 保留互补状态，不保证它们都对标签有用 |
| 实例归一化后丢尺度 | 原loc/scale与六个质量/尺度摘要作30维旁路 | 原尺度可被方向头读取，不是从hidden猜回 |
| 128后又立刻线性32再池化 | 非线性发生在每股票token内；查询汇聚后才读出 | 不再等价于仅对原embedding均值作D→32固定线性映射 |
| Chronos4608维大投影 | 六通道共享768→64→128 adapter，加type embedding | 完整头112,177参数，非前版598,497；state-only实际连接11,697 |
| 新adapter也在10步冻结 | 新adapter/query/读出持续训练100逻辑步 | 有持续适配能力；是否过拟合由原123周BCE选择判断 |
| 新视图初始破坏原信号 | 残差出口零初始化，修正范围±0.5logit；每头把step0纳入验证候选 | 初始逐位等于原模型；每头验证无改善可选0，不保证集成/测试/未来表现不退步 |
| Chronos token数压过其它视图 | 各视图先独立汇聚，再等权合并 | 12个Chronos token不会只因数量多而默认占六倍权重 |

不是单纯扩大模型。新适配器只读冻结状态，用473个周标签学一个约11万参数的头；dropout、较小学习率、梯度裁剪与验证选择用于限制拟合，仍须报告真实结果。BASE_FUSION与BASE_STATE分开，防止把简单尺度修正的效果全部算给预训练表示；NO_STATE与MEAN检查尺度和学习汇聚；FREE_K/FREE_C仍用旧取法单独检查新增adapter的冻结门。

所有臂使用同一旧40/10任务、473/123/295、708固定增强，全部24头锁定后才产生新候选历史预测，再分别指导原20/10及当前P6线性名单。大基座不更新，不做PCA，原baseline只作为冻结先验和对照。全部历史已读、预训练重叠及原交易代理限制不因架构变化消失。
