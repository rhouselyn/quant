# 预训练金融/时间序列基座生成周度股票 embedding 的可行性审计

日期：2026-11-30，Asia/Shanghai。状态：complete（静态研究）；未下载权重、未生成 embedding、未训练或回测。本文只使用论文、官方模型卡、官方仓库与源码。项目口径以当前登记的 `p6-linear-old-bce-v1` 和所选实验批次为准；已有历史窗口已反复读取，因此任何历史结果都只能算探索性复核，不能再称独立确认。

## 结论

**技术上可做，但“有隐藏状态”不等于“有可迁移的逐股 alpha 表征”。** 最值得先验证的是：

1. **Kronos-mini/small**：输入与 A 股日 K 线最匹配，MIT 权重可得，4.1M/24.7M；源码 `decode_s1` 明确返回 `[batch, seq_len, d_model]` 的 context。它是本轮最优先的金融专用冻结特征候选。[模型卡与模型族](https://huggingface.co/NeoQuasar/Kronos-small) · [`decode_s1` 源码](https://github.com/shiyu-coder/Kronos/blob/master/model/kronos.py#L882-L928) · [论文](https://arxiv.org/abs/2508.02739)
2. **Chronos-2**：Apache-2.0、120M、原生多变量/协变量/组内跨序列，且官方 `Chronos2Pipeline.embed` 真正返回最后一层编码器状态；适合每股内部联合 OHLCV 的 SELF 臂。不要首轮把全部候选股塞进一个 group。[模型卡](https://huggingface.co/amazon/chronos-2) · [2.1.0 的 embed 公告](https://github.com/amazon-science/chronos-forecasting/discussions/390) · [源码](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py#L979-L1051)
3. **Chronos-Bolt-mini/small 或 MOMENT**：作为通用时间序列表征对照。Bolt 有稳定 `embed` API、便宜但单变量；MOMENT 有正式 `EMBED` 任务，但各通道先独立编码再聚合，并不学习 OHLCV 通道间注意力。[Bolt 源码](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py) · [MOMENT 模型卡](https://huggingface.co/AutonLab/MOMENT-1-large) · [MOMENT `embed` 源码](https://github.com/moment-timeseries-foundation-model/moment/blob/main/momentfm/models/moment.py)

TimesFM、Lag-Llama、Moirai、Timer 都主要是**预测模型**。其中部分源码可读到内部 hidden state，但缺稳定的高层 embedding 契约，且预测目标没有证明能迁移到 A 股横截面相对收益。FinBERT 只处理文本，不能接 OHLCV；最多是未来另立的 PIT 新闻/公告分支。

更重要的否决项是**预训练语料时间污染**。Kronos 论文明确说预训练数据截至 **2024-06**、测试从 2024-07 开始；同时把上海交易所列为 in-distribution，说明 A 股并非未知资产域。[论文数据边界与交易所清单](https://arxiv.org/html/2508.02739#A4.SS3.SSS1) 因此本项目 2021-01 至 2024-06 绝不能用该公开权重声称样本外，2024-07 以后虽然晚于基座截止，却已被本项目反复读取，仍只能算探索性历史复核。Chronos-2、TimesFM 等使用大规模公开/聚合预训练集，对目标资产覆盖和逐资产截止的披露更弱，也不能默认历史 A 股未被看过。严格的项目级确认仍只能来自冻结模型、预处理、头和规则之后的新前瞻周。

## 模型逐项核对

| 模型 | 输入模态与横截面能力 | 是否真的可取 embedding | 权重、许可、上下文与算力 | 对本项目判断 |
| --- | --- | --- | --- | --- |
| **Kronos-mini/small/base** | 金融 K 线专用；tokenizer 联合量化六维 OHLCVA（open/high/low/close/volume/amount），单次输入仍是一只资产的序列；没有原生股票横截面注意力。[论文输入定义](https://arxiv.org/html/2508.02739#S2) | **有可复用 hidden state，但无独立 `embed()` 包装。** `decode_s1` 文档与源码返回 s1 logits 及 Transformer context；tokenizer 离散 ID 本身不是 embedding。 | MIT；4.1M/24.7M/102.3M；mini context 2048，small/base 512；large 499.2M 未公开。small 为 F32 约 99MB，普通 CPU/GPU 可做离线批量。[官方模型卡](https://huggingface.co/NeoQuasar/Kronos-small) | **优先级 1。** 最贴合日线 OHLCVA；先做每股 frozen SELF 表征，再交给本地截面头。预训练截至 2024-06，且上海交易所在预训练分布内；只能把 2024-07 后当基座时间 OOS，不能把项目已读历史当新确认。 |
| **Chronos-2** | 原生单变量、多变量、past-only/known-future 协变量及 group attention；可把一股的 OHLCV 作为 5 个 variates。 | **有官方 API。** `Chronos2Pipeline.embed` 返回最后层状态；每个任务约为 `(n_variates, num_patches+2, 768)`，另有 loc/scale。REG 是分隔/attention sink，不是经验证的 CLS。 | Apache-2.0；120M、F32 约 478MB；context 8192、最大预测 1024、patch 16。官方报 A10G 上超过 300 条序列预测/秒并支持 CPU/GPU，但该数不是 embedding 吞吐。[模型卡](https://huggingface.co/amazon/chronos-2) · [配置](https://huggingface.co/amazon/chronos-2/blob/main/config.json) · [论文](https://arxiv.org/abs/2510.15821) | **优先级 2。** 首轮只做每股 5-variate SELF；跨股 group 必须另立实验并配 matched SELF。2026 年仍有 embed CUDA 修复活动，需固定 revision 并做 CPU/CUDA/批次一致性冒烟。[PR #525](https://github.com/amazon-science/chronos-forecasting/pull/525) |
| **Chronos-Bolt** | 单变量 patch 模型；没有 OHLCV 联合、协变量或跨股票学习。 | **有官方 API。** `ChronosBoltPipeline.embed` 返回 patch hidden states 与 loc/scale。 | Apache-2.0；9M/21M/48M/205M；context 2048，patch 16，预测 64。官方称相对同规模原 Chronos 最多快 250 倍、省内存 20 倍。[仓库](https://github.com/amazon-science/chronos-forecasting) · [mini 模型卡](https://huggingface.co/amazon/chronos-bolt-mini) | **优先级 3/低成本控制。** 可分别编码收益、振幅、量等通道再固定聚合，但不能把这种做法称联合 OHLCV 表征。 |
| **原 Chronos-T5** | 单变量、等间隔数值序列；缩放后量化为 token。 | **有官方 API。** `ChronosPipeline.embed` 返回 T5 encoder states 与 scale。 | Apache-2.0；8M/20M/46M/200M/710M；context 512、预测 64。[源码](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos.py) · [论文](https://arxiv.org/abs/2403.07815) | 可做控制，但上下文短且通常被 Bolt 的效率支配。完整预测的自回归采样成本与只取 encoder embedding 不应混用。 |
| **TimesFM 2.5** | 200M decoder-only patch 模型，输入仍是一条 1D 序列；XReg 是外部协变量回归，不进入 backbone 表征。 | **低层可取，不是 TimesFM 专用稳定 API。** Google 实现内部返回 input/output embeddings；Transformers 端可返回 `last_hidden_state`/逐层 states。pooling 完全是下游自定义。[Google 源码](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_flax.py) · [Transformers 文档](https://huggingface.co/docs/transformers/model_doc/timesfm2_5) | Apache-2.0；context 16384、patch 32、hidden 1280、20 层，F32 权重约 0.9GB。官方估算小批约 1.5GB RAM，GPU batch32 约 1.2GB。[模型卡](https://huggingface.co/google/timesfm-2.5-200m-pytorch) · [系统要求](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/system_requirements.md) | **次级控制。** 单变量和非稳定 embedding 契约使其排在 Chronos-2/Bolt 之后。必须锁 2.5，不可自动升级。 |
| **TimesFM 3.0** | 330M，原生多变量、协变量；时间与 variate 交替注意力。 | 官方资料聚焦预测，未提供与 Chronos-2 同等级的稳定 embedding API；可读内部状态不等于正式表征接口。 | 代码 Apache-2.0，但自托管权重为 `timesfm-non-commercial-license-v1.0`，限制非商业/非生产；商业使用走 Google Cloud/BigQuery。[模型卡](https://huggingface.co/google/timesfm-3.0-pytorch) · [官方博客](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) | **只可研究，不作为可部署候选。** 许可和接口足以让它退出首轮。 |
| **Moirai / Moirai-2** | any-variate，多变量 target 与动态实值协变量；适合多通道输入。 | 官方 `forecast` 返回样本/分布；**没有稳定 `embed` API**，需 hook 或 fork 内部 encoder 并自行定义 pooling。 | `uni2ts` 代码 Apache-2.0；Moirai-2 权重模型卡为 CC-BY-NC-4.0，small 约 11.4M、`d_model=384`。wrapper 可设长 context，但不是无条件的固定性能保证。[官方仓库](https://github.com/SalesforceAIResearch/uni2ts) · [Moirai-2 模型卡](https://huggingface.co/Salesforce/moirai-2.0-R-small) · [论文](https://arxiv.org/abs/2511.11698) | **延期。** 模态匹配较好，但权重非商用且要维护私有 hidden-state 接口。 |
| **Lag-Llama** | 单变量概率预测；目标的 lag、缩放和可选日历特征，不联合 OHLCV/股票。 | **无官方 API。** 最终 RMSNorm hidden 随即进入 Student-t 参数头；公开 forward 返回分布参数、loc、scale，需改源码或 hook。[源码](https://github.com/time-series-foundation-models/lag-llama/blob/main/lag_llama/model/module.py) | Apache-2.0；2.45M、约 9.8MB safetensors；训练 context 32，官方建议试 32–1024 并对超训练长度用 RoPE scaling。[模型卡](https://huggingface.co/time-series-foundation-models/Lag-Llama) · [论文](https://arxiv.org/abs/2310.08278) | 仅廉价负对照；小不等于适配横截面表示。旧 GluonTS/Lightning 栈增加维护成本。 |
| **Timer / Timer-XL / Timer-S1** | Timer/XL 是预测型时序模型；XL 声称任意长度/变量。Timer-S1 是大规模 MoE 预测模型。 | 官方快速路径均以预测为主，**未提供稳定 embedding 契约**；取隐藏层需要自定义代码。 | Timer base 约 84M、论文 context 1440；Timer-XL 代码 Apache-2.0。Timer-S1 8.3B 总参数、每 token 0.75B、context 11520，模型卡建议至少 40GB A100/H100。[Timer 仓库](https://github.com/thuml/timer) · [Timer-XL 仓库](https://github.com/thuml/Timer-XL) · [Timer-S1 模型卡](https://huggingface.co/bytedance-research/Timer-S1) | Timer 84M 可排队后研究；**Timer-S1 直接因算力与接口退出本地首轮。** |
| **MOMENT-1-large** | 通用多通道输入，但源码将 channels reshape 到 batch 后独立编码，再 mean/concat；没有跨通道注意力。 | **有正式表示任务。** `task=EMBED` 和 `embed()` 返回 patch-level 表征。 | MIT；约 0.3B、F32 约 1.2GB 下限；seq_len 512、patch 8、hidden 1024、24 层。[模型卡](https://huggingface.co/AutonLab/MOMENT-1-large) · [配置](https://huggingface.co/AutonLab/MOMENT-1-large/blob/main/config.json) · [论文](https://arxiv.org/abs/2402.03885) | **通用表征控制。** 接口干净，但非金融预训练且各通道独立；不能说已建模 OHLCV 联动。 |
| **FinBERT** | BERT 文本模型；Prosus 版是英文金融情绪，中文 tone 版也是文本 token。**不能输入 OHLCV。** | 文本 `[CLS]`/hidden 可取，但它是新闻/公告语义，不是价格序列表征。 | Prosus 版 hidden 768、12 层、max tokens 512；代码仓库 Apache-2.0，但 HF 权重许可字段不清，官方仓库仍有 [许可问题 #76](https://github.com/ProsusAI/finBERT/issues/76)。[仓库](https://github.com/ProsusAI/finBERT) · [配置](https://huggingface.co/ProsusAI/finbert/blob/main/config.json) · [论文](https://arxiv.org/abs/1908.10063) | **从本任务排除。** 只有具备发布时间、实体映射、修订与缺新闻掩码的 PIT 中文文本库后，才另立正交文本分支。 |

补充：IBM Tiny Time Mixers 很小且 `output_hidden_states=True`，Apache-2.0、约百万参数、512/1024 context，也可作为极轻量控制；它仍是预测基座，不是金融横截面表征。[模型卡](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) · [源码](https://github.com/ibm-granite/granite-tsfm/blob/main/tsfm_public/models/tinytimemixer/modeling_tinytimemixer.py)

## 不能跨越的解释边界

- **预测隐藏状态不是已验证的股票 embedding。** “可从源码取得 tensor”只证明工程可行，不证明它保留相对收益、方向或可交易尾部信息。pooling（末 token、均值、特殊 token）本身就是待锁超参。
- **单变量模型不能伪装成联合 OHLCV 模型。** 分别编码五个通道再拼接，通道交互只发生在下游头；它与 Chronos-2 的 variate attention、Kronos 的联合 K 线 tokenizer 是不同假设。
- **逐股表示不能单独产生“全多/全空”。** 排序头只确定周内 top/bottom。要生成当前系统的全多空方向，还需把候选集合/两腿状态聚合后训练单独 BCE 方向头，或预登记从逐股概率到整周方向的固定映射；不能用测试期阈值补齐。
- **实例归一化会丢尺度。** Chronos/TimesFM/Bolt 的 hidden state 不是价位、成交额、市值和流动性的充分统计；应把官方 loc/scale 及项目内 PIT 尺度特征另存，且只用训练期拟合坐标标准化。
- **跨股 group 是另一项实验。** Chronos-2 把全候选放同一 group 会使某股 embedding 依赖当周成员、batch 切分和缺失结构。必须先有同权重、同样本、同头、同预算的 per-stock SELF；再单独做固定行业/固定 group 方案，并检验股票顺序不变性、batch 不变性和候选增删敏感性。
- **历史污染不可由冻结消除。** 冻结只阻止本项目标签回传，不会抹去基座预训练时可能见过的市场历史。每个缓存必须记录 checkpoint revision、发布时间、已知语料截止、输入/预处理/pooling hash；截止未知就标 `pretraining_overlap_unknown`。

## 候选优先级与停止线

| 层级 | 候选 | 用途 | 首轮处置 |
| --- | --- | --- | --- |
| P0 | Kronos-mini/small | 金融专用逐股 OHLCVA 表征 | 实现 frozen SELF；mini/small 只选一个主规格，另一个仅做容量敏感性而非同时搜参。 |
| P0 | Chronos-2 | 原生多变量 SELF 表征 | 每股内部 5-variate；锁定一个 pooling，保留 loc/scale。 |
| P1 | Chronos-Bolt-mini/small | 快速单变量通用控制 | 分通道编码；明确标注无通道交互。 |
| P1 | MOMENT 或 TTM | 显式表示/极轻量通用控制 | 二选一，避免模型动物园式扩张。 |
| P2 | TimesFM 2.5、Lag-Llama、Timer 84M | 低层 hidden/预测器迁移 | 仅在 P0 有正证据后进入。 |
| 暂停 | TimesFM 3、Moirai-2、Timer-S1、FinBERT | 非商用许可、无稳定接口、算力过大或模态错误 | 不进入 OHLCV 首轮与部署候选。 |

## 最小可证伪实验

目标不是先证明能赚钱，而是回答一个窄问题：**在固定候选、标签和头算法下，冻结外部预训练表示是否含有当前本地表示/原始特征没有的、可泛化的周度截面或方向信息？**

1. **固定批次与因果输入。** 选择并登记一个现有批次，完全锁住周列表、候选名单、标签、交易窗口、费用、缺失处理和头训练预算。每个 `(decision_week, stock)` 只读取当周决策时已知的最近 256 个交易日日线；复权、停牌、量和行业均沿项目 PIT 限制。禁止先编码完整历史再切片。
2. **四个最小臂。** `A` 当前本地向量/登记头；`B` 相同日线信息的简单固定特征或随机冻结同构网络；`C` Kronos-small frozen context；`D` Chronos-2 per-stock 5-variate frozen state。首轮不做跨股 group、不微调 backbone、不拼接多个赢家、不改候选。
3. **固定读出。** 每个模型预登记一个 pooling（优先“最后有效历史 state”或历史 patch 均值二选一），投到相同维数；各坐标只在训练周拟合标准化。用同一线性/小 MLP 排序头和同一候选集合聚合 BCE 方向头，种子、样本权重、冻结步、选步和预算完全一致。完整权重随机化/股票对应打乱是必须的负对照。
4. **先过表征门。** 检查确定性、CPU/CUDA误差、单样本与批量 SELF 一致、未来值扰动不影响历史 embedding、缺失/停牌掩码、候选顺序不变、embedding 非塌缩。任一失败即停止经济回放。
5. **验证读数。** 表征层报告验证 BCE、AUC、周 RankIC、top/bottom 命中及 paired seed 差；交易层再报告多腿、空腿、同资本全多空、10/30bp、Sharpe、MDD、换手、逐年和周块配对区间。种子不是独立市场样本；历史点估计不得改写成未来收益。
6. **明确停止条件。** Kronos 的原验证窗早于其 2024-06 预训练截止，不能作为无污染 gate；其第一道有意义的时间外门只能放在 2024-07 后，并明确这是项目已读历史。若 `C` 与 `D` 都不能在各自可用的锁定验证段同时优于 `A/B` 的主要概率/排序指标，或改善来自少数周、随机权重也相同，则结论为“没有证据支持预训练带来可用增量”，停止 group attention、concat、backbone 微调和更大模型。只有 P0 至少一臂通过，才注册第二批“本地+外部 concat”及 Chronos-2 固定 group 对 matched SELF 的增量实验。

即使历史验证通过，也只能说“值得冻结后前瞻”；由于外部语料截止/资产覆盖无法完整认证，不能把既有 2021–2026 历史命名为干净 OOS，更不能直接替换当前登记组合。预生成 embedding 的合理工程形态是离线缓存并绑定 `(model revision, input hash, preprocessing hash, pooling, dtype)`，不是在每周交易路径中临时下载或动态换版本。
