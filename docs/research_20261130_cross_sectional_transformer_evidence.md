# 周频股票横截面全局 Transformer：一手来源证据与可验证假设

## 元信息

- 日期时间：2026-11-30 17:30:34 +08:00（Asia/Shanghai）
- 状态：**完成——一手来源书面调研；未运行项目实验，因此不构成模型效果结论**
- 范围：周频股票横截面的全局 Transformer、正负信号表示、top-p / nucleus 截断、可学习软阈值、alpha-entmax、MultiMax、DyT，以及 `xCT` / `xCFormer` / `XCTransformer` 名称辨析。
- 只读检索边界：已完整阅读 `docs/INDEX.md`、`docs/research_lessons.md`、`docs/research_recording.md`；外部证据只采用论文原文、正式论文集页面、作者/机构官方页面和作者官方代码。未修改代码或配置，未启动训练、回测或评价，未扩展项目队列。
- 时效与完备性边界：检索截至上述时间；名称的否定性结论只表示“在本轮明确检索边界内未由可靠一手来源确认”，不表示该名称绝对不存在。

## 证据标签

- **[论文事实]**：论文、正式论文集、作者官方代码或官方文档直接支持。
- **[推断]**：由论文机制和本项目问题推出，但不是原论文对周频股票数据的实证结论。
- **[本项目待验证假设]**：必须在本项目锁定的数据、切分、成本和评价口径下做配对实验，不能先写成结论。

## 结论摘要

0. **本项目当前 P6 单股塔尚无全局逐股注意力，但也不是完全“逐股孤立”。** 30 维输入先做训练前缀缩放和同周横截面 z-score；每股的 40 周窗口由时间 Transformer 独立编码，随后只通过行业均值、市场均值参与收益均值分解。所选 P6 配置明确禁用 `cross_stock_layers`，所以它没有 `N×N` 的同周逐股交互。
1. **加入“全局横截面注意力”在结构上合理，但应按集合模型实现，不等于应直接使用深而大的标准 Transformer。** 股票横截面在同一时点是集合；输出到每只股票时应保持对股票排列的置换等变性。Set Transformer 给出了无位置编码自注意力处理集合及其二次复杂度/诱导点降复杂度的直接依据。金融论文 MASTER 和 2026 年的一篇单作者股票预印本给出跨股票注意力先例，但都不能证明它优于无横截面模块，更不能直接外推到本项目周频设定。
2. **正负预测方向首先应放在最终的有符号股票分数，而不是强迫注意力概率本身承担“看多/看空”语义。** 标准注意力系数是非负且和为 1，但 value 和输出投影可为负，所以“正注意力”不等于“正 alpha”。统一 raw score 是最小、最可识别的基线；`tanh(raw score)` 仍保序，但会压缩幅度。显式双路只有在多空两路有独立监督、约束或确切机制目的时才值得增加。
3. **top-p 是解码期随机采样规则，不是已验证的注意力训练方法。** 把它搬到股票注意力可作为项目假设，但硬排序和集合成员跳变不利于端到端学习，且相对累计质量阈值会丢掉绝对置信尺度。它更适合固定 `p` 的推理/消融，而不是首个可学习抑噪器。
4. **alpha-entmax 是最直接的可微、精确稀疏注意力候选。** 它在概率单纯形上产生非负权重；`alpha>1` 可给出精确零，但不能表达负边。先比较 softmax 与固定 `1.5-entmax`，再考虑每头学习 alpha，比直接引入硬 top-p 更可控。
5. **MultiMax 已确认是 ICML 2024 论文，不是泛称。** 作者为 Yuxuan Zhou、Mario Fritz、Margret Keuper；其核心是在 softmax 前用分段可学习的 logit 变换同时压低小 logit、压缩大 logit 间差距，从而兼顾近似稀疏和多峰。它最终仍经过普通 softmax，所以有限 logit 下不会产生精确零；这与 entmax 有本质区别。
6. **DyT（Dynamic Tanh）解决归一化替换，不是注意力稀疏、top-p 或正负信号路由。** 它可以作为独立的 LayerNorm/RMSNorm 消融，但不应和注意力去噪同时更换，否则无法归因。
7. **确有名为 XCTFormer 的 2026 TMLR 时间序列模型；它不是 `xCT`、`xCFormer` 或 `XCTransformer` 的同义词。** 本轮仍未确认后三个拼写存在与股票横截面语境相符、由可靠一手来源定义的架构，不能借用近似名称的机制。
8. **当前 P6 的归一化位置正是 DyT 论文所针对的类型，但不能称为“已经符合 DyT 规律”。** 四层时间塔共有 11 个 LayerNorm、8 个 Q/K RMSNorm，之后还有一次功能性的 L2 normalize。DyT 可以逐个替换 LayerNorm/RMSNorm；输入数据的横截面 z-score 和最终 L2 则是不同职责，不能随 DyT 一并删除。

## 1. 周频股票横截面加入全局 Transformer 是否合理

### 1.1 通用与集合建模证据

**[论文事实] 标准 Transformer 的注意力机制。** `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V`。softmax 权重非负、每行归一，但被加权的 `V` 和后续线性投影并不受非负约束。原论文还给出 self-attention 对序列长度的二次复杂度 `O(n^2 d)`。[Attention Is All You Need（arXiv）](https://arxiv.org/abs/1706.03762)，[论文 PDF](https://arxiv.org/pdf/1706.03762)

**[论文事实] Set Transformer 把集合处理的对称性写进模型。** 论文以无位置编码的 self-attention block 建模集合元素间交互；SAB 对输入排列是置换等变的，集合汇聚后才形成置换不变输出。完整 SAB 的计算量随集合大小二次增长，ISAB 通过固定数量的 inducing points 将复杂度降为 `O(nm)`。[Set Transformer（arXiv）](https://arxiv.org/abs/1810.00825)

### 1.2 金融直接先例及边界

**[论文事实] MASTER 是跨股票注意力的正式金融先例。** AAAI 2024 的 MASTER 在每个时间步进行 inter-stock aggregation，并与 intra-stock temporal aggregation 交替，用于市场引导的股票表示和收益排序。[AAAI 正式论文 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/27767/27575)，[arXiv](https://arxiv.org/abs/2312.15235)，[作者官方代码](https://github.com/SJTU-DMTai/MASTER)

**[论文事实] MASTER 没有把所有时间×股票 token 粗暴地做一次全连接注意力。** 论文指出，直接把完整时空域交给一个 Transformer 会形成很大的视野，而金融年度交易日有限、优化困难，因此选择交替的时间内/股票间聚合。论文实验是日频 CSI300/CSI800，并非周频。官方仓库还说明发布的是 lightweight core，原始代码因保密不能公开；仓库记录了早期公开数据处理使验证/测试只保留约 95% 股票的问题，故复现边界必须单独标注。[MASTER 论文 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/27767/27575)，[MASTER 官方仓库](https://github.com/SJTU-DMTai/MASTER)

**[论文事实] 2026 年预印本直接使用了 “cross-sectional Transformer”。** 单作者预印本 *Which Past Matters? Training History and Multi-Forecast Horizon in Equity Transformers* 在每个预测时点把完整股票 snapshot 当作 token 集合，注意力沿股票维度运行；每个 origin 平均约 973 只股票，变长横截面用 padding mask，不设股票间 causal ordering。固定架构为一层 pre-norm、4 heads、`d_model=32`，输出 5–120 分钟的盘中 residual-return 预测。[arXiv 摘要页](https://arxiv.org/abs/2611.23126)，[架构原文](https://arxiv.org/html/2611.23126v1#S4)

**[证据边界]** 上述 2026 论文是 2026-11-17 提交的单作者 v1 预印本，任务是盘中 5–120 分钟而非周频；论文固定 cross-sectional Transformer，主要比较历史采样/训练窗口，没有 `no-cross-sectional-attention` 因果对照。因此它只能证明这种构造在股票预测中可执行，不能证明全局注意力优于无横截面模块。

### 1.3 对本项目的含义

**[推断] 结构合理性来自“同一周横截面股票之间有条件关系”，而不是 Transformer 名称本身。** 若每周输入为 `N × d` 的股票集合、输出为 `N` 个股票分数，则合适的全局模块应满足：

- 股票顺序置换后，输出分数以相同方式置换；
- 不给股票槽位加入任意顺序位置编码；行业、规模、市场状态等可以作为特征或有定义的关系偏置；
- 缺失股票和每周变化的股票池通过 mask 明确处理；
- 在 `N` 较大时监测 `O(N^2)` 显存、延迟和噪声传播。

**[推断] 周频降低了时间方向的独立训练样本数。** 同样的日历跨度下，周频标签远少于日频；因此日频或盘中先例不能抵消本项目的过拟合风险。更稳妥的起点是浅层、残差式、可旁路的横截面 block，并与不含全局模块的原基线在完全相同预算下比较。

**[本项目待验证假设]** 一个小型、无股票顺序位置编码、置换等变的横截面 self-attention block，能在锁定周频切分与成本口径下改善样本外排序/组合指标，且增益不是由参数量、股票池泄漏或行业暴露变化造成。

### 1.4 本项目已有跨股票证据

**[本地代码事实] 当前所选 P6 不是全局横截面 Transformer。** 冻结配置是 580 只股票、40 周×30 特征、`d_model=128`、四层四头的 `financial_return_v1`。模型先将每只股票独立送入时间 `AttentionEncoder`，再对同周 embedding 计算行业均值 `cg` 和市场均值 `cm`，把条件收益均值分解为市场、行业和个股 alpha 三部分。配置校验将 `cross_stock_layers` 列为不兼容项。因此它拥有横截面输入缩放与行业/市场汇总，但没有逐股的同周 `N×N` 关系更新。[冻结配置](../outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1/config.yaml)，[独立时间编码与分解](../src/quant_mvp/financial_return.py#L258)

**[本地实验事实] 项目已经检验过一层稠密 softmax 跨股注意力，结果降低了普通版本的先验。** 旧 M2a 的零初始化门基本保持旁路，相对 baseline 为 -4.1 bp/周（t=-0.99），结论是不充分；M2b 将残差门打开到约 10%，模块实际参与打分，相对 baseline 为 -4.7 bp/周（t=-1.10），未达到预注册“必须为正”的采用条件。该结果关闭的是那一本模型上的“单层、稠密 softmax、MASTER-style”设计，不足以证明 P6 embedding 上的稀疏/分腿版本无效；但它意味着不能把再跑一个同型稠密块当成高优先级创新。[M2a/M2b 登记与结果](experiment_ledger.md#204-m2-跨股票-attentionm2a-inconclusive不是-kill)

**[推断]** 若在 P6 上重开，必须有新识别内容：例如固定 `1.5-entmax`、输出分腿构造，或新的 tokenizer；并同时保留稠密 softmax 与参数量匹配、但不跨股的 SELF/MLP 控制。否则即使收益变化，也无法分辨来自全局关系还是新增参数。

## 2. 正负信号：统一有符号分数还是显式双路

### 2.1 注意力权重的正负与 alpha 方向不是同一件事

**[论文事实]** 标准注意力的 softmax 系数属于概率单纯形，但输出是它对 value 向量的加权和；value 与后续投影可以有任意符号。[Transformer 原论文](https://arxiv.org/abs/1706.03762)

**[推断]** 因而无需让注意力权重直接变成负数，模型仍可输出负的未来收益分数。需要分清三层：

1. `a_ij`：股票 `i` 如何读取股票 `j` 的关系权重；
2. `v_j`：被读取的信息内容，可含正负维度；
3. `s_i`：最终用于排序或构造组合的有符号分数。

把第 1 层的符号直接解释成“股票 j 对股票 i 看多/看空”需要额外识别约束；否则该解释会受到 value 投影重参数化影响。

### 2.2 统一有符号分数

建议的最小基线是：

```text
s_i = head(h_i)                 # raw signed score
```

如果组合构造需要有界值，可比较：

```text
s_i = tanh(head(h_i) / tau)
```

**[推断]** `tanh` 严格单调，所以只按分数排序时不会改变次序；但若将分数幅度直接映射成仓位，它会压缩尾部、改变相对仓位和梯度。`tau` 必须在验证集确定或受约束学习，不能把“有界”自动写成“更稳健”。

**[论文事实与数学推断]** RankNet 的成对概率只依赖两只股票的分数差 `s_i - s_j`；因此，若训练目标只有这类成对排序项，给同一横截面的所有分数加上相同常数不会改变损失，`0` 本身就没有被识别为“预期收益正负”的分界。[RankNet / Learning to Rank using Gradient Descent（Microsoft Research）](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)，[论文 PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf)

**[推断]** 因此要区分两种用途：若组合只做横截面 top/bottom 分位，多空由相对排序定义，raw score 足够；若把 `sign(s_i)` 解释成绝对收益方向，或按 `|s_i|` 直接决定仓位，就需要点预测/方向监督、验证集校准或明确的横截面中心化与风险缩放。`tanh` 只能改变幅度，不能补上缺失的零点识别。

**[本项目待验证假设]** 统一 raw signed score 在相同容量下优于或不劣于显式多空双头，并具有更低的方差和更清晰的归因。

### 2.3 显式双路

可定义：

```text
s_i = s_i^(+) - lambda * s_i^(-),   s_i^(+), s_i^(-) >= 0
```

**[推断]** 如果最终只监督差值 `s_i`，则许多 `s_i^(+)` / `s_i^(-)` 组合给出同一结果，分解不可识别；双路也增加参数量，容易把容量增益误当成符号结构增益。只有当两路对应明确不同的标签、损失、风险约束或交易机制时，显式双路才有额外语义。

**[论文事实] Differential Transformer 是“两个注意力分布相减”的真实先例。** 它通过两张 softmax attention map 的差抵消共同噪声，并在语言建模上报告收益；这证明差分注意力是可实现机制，但没有提供股票多空路由的证据。[Microsoft Research 官方页面](https://www.microsoft.com/en-us/research/publication/differential-transformer/)，[论文 arXiv](https://arxiv.org/abs/2410.05258)，[官方代码](https://github.com/microsoft/unilm/tree/master/Diff-Transformer)

**[本项目待验证假设]** 只有在提供 leg-specific 监督/约束后，显式多空双路才会相对统一 signed score 产生可重复增益；否则应保留统一分数作为主基线。

## 3. Top-p / nucleus 与可学习软阈值

### 3.1 Top-p 的原始定义与边界

**[论文事实]** Nucleus sampling 对已排序的 token 概率选择累计概率至少达到 `p` 的最小集合，集合内重新归一化后随机采样。它针对开放式文本生成中不可靠的长尾，是推理/解码策略，不是注意力训练层。[The Curious Case of Neural Text Degeneration（arXiv）](https://arxiv.org/abs/1904.09751)，[论文 PDF](https://arxiv.org/pdf/1904.09751)，[作者生成代码](https://github.com/ari-holtzman/degen)

把它迁移到横截面注意力可写成：

```text
q_ij = softmax(a_i)_j
S_i(p) = 按 q_ij 降序后，累计质量首次 >= p 的最小集合
w_ij = q_ij * 1[j in S_i(p)] / sum_{k in S_i(p)} q_ik
```

**[推断]** 该迁移存在四个问题：

- 排序和集合成员在边界处跳变，`p` 不能用普通反向传播稳定地学习；
- `p` 控制的是相对累计概率，不是原始关系分数的绝对可信度；
- softmax 强制每行总质量为 1，即使某只股票没有可信邻居，也必须分配注意力；
- 股票池大小、softmax 温度和 logit 方差变化都会改变保留数量。

**[本项目待验证假设]** 固定 `p` 的 hard top-p 只作为推理期或训练/推理一致的离散消融；必须报告平均/分位保留数量、股票池大小敏感性和换手变化。首轮不把 `p` 设成自由可学习参数。

### 3.2 可学习软阈值

**[论文事实]** Soft Threshold Weight Reparameterization（STR）使用类似 `sign(x) * ReLU(|x|-tau)` 的可学习阈值对网络权重进行稀疏重参数化，并学得非均匀稀疏度；它不是注意力论文。[STR arXiv](https://arxiv.org/abs/2002.03231)，[Microsoft Research 官方页面](https://www.microsoft.com/en-us/research/publication/soft-threshold-weight-reparameterization-for-learnable-sparsity/)，[作者代码](https://github.com/RAIVNLab/STR)

迁移到有符号关系分数的候选形式：

```text
tau_h = softplus(theta_h)
u_ij = sign(a_ij) * ReLU(abs(a_ij) - tau_h)
w_ij = u_ij / (epsilon + sum_j abs(u_ij))       # 或固定 RMS 标度
```

**[推断]** 这会保留符号、允许全部关系被抑制，但有死区梯度、全零塌缩、阈值与 logit 尺度互相补偿等风险。它也不再是概率注意力。残差旁路、每头存活率、`tau_h`、输出尺度和全零行比例必须同时监测。

**[本项目待验证假设]** 如果核心问题确实是低置信关系噪声，而非需要概率解释，则受约束的 per-head soft threshold 可能优于 hard top-p；该假设只能在 softmax/entmax/MultiMax 匹配基线后检验。

### 3.3 允许“不关注任何对象”的相关先例

**[论文事实]** Rectified Linear Attention（ReLA）用 ReLU 替代 softmax，产生稀疏权重，也允许一行全部为零；论文报告机器翻译结果可与标准 attention 竞争，同时需要专门的归一化/门控和初始化来稳定训练。[EMNLP 论文集](https://aclanthology.org/2021.emnlp-main.523/)，[arXiv](https://arxiv.org/abs/2104.07012)，[论文所列代码](https://github.com/bzhangGo/zero)

**[推断]** ReLA 支持“没有可信邻居时不必强制分配质量”这一机制方向，但没有周频股票证据。

## 4. Alpha-entmax

### 4.1 已发表机制

**[论文事实]** alpha-entmax 是对 softmax 的 Tsallis-entropy 广义化：

```text
entmax_alpha(z) = argmax_{p in simplex}  p^T z + H_alpha(p)
```

`alpha=1` 退化为 softmax，`alpha=2` 为 sparsemax；`alpha>1` 可产生精确为零的分量。论文给出 `1.5-entmax` 的高效精确算法及一般 alpha 的算法。[Sparse Sequence-to-Sequence Models（arXiv）](https://arxiv.org/abs/1905.05702)，[官方实现](https://github.com/deep-spin/entmax)

**[论文事实]** Adaptively Sparse Transformers 允许每个 attention head 学习自己的 alpha，使不同 head 在稠密到稀疏之间自适应，并在机器翻译上验证。[Adaptively Sparse Transformers（arXiv）](https://arxiv.org/abs/1909.00015)，[官方实现同仓库](https://github.com/deep-spin/entmax)

### 4.2 与其他候选的区别

| 方法 | 是否精确零 | 是否非负且和为 1 | 是否可表达负边 | 原始证据场景 |
|---|---:|---:|---:|---|
| softmax | 否 | 是 | 否 | 序列注意力 |
| hard top-p 后重归一 | 是 | 是 | 否 | 文本解码，不是注意力训练 |
| alpha-entmax (`alpha>1`) | 是 | 是 | 否 | 稀疏序列注意力 |
| MultiMax + softmax | 否（有限 logit） | 是 | 否 | 视觉/语言注意力 |
| signed soft threshold | 是 | 否 | 是 | 从权重稀疏机制迁移，非原生注意力证据 |
| ReLA | 是 | 否 | 否（ReLU 输出） | 机器翻译注意力 |

**[推断]** 如果目标是“概率式、可微、精确稀疏的邻居选择”，entmax 与问题最匹配；如果目标是“多组强关系都保留，同时压低小关系”，MultiMax 更匹配；如果目标是“抑制性/负关系”，两者都不直接解决，需要 signed value、差分路径或 signed attention。

**[本项目待验证假设]** 依次比较 softmax、固定 `1.5-entmax`、受约束的 learned-alpha；记录每头 alpha、非零支持数、注意力熵、全局块输出范数和样本外稳定性。若 learned-alpha 经常贴近 1 或边界，应保留固定版本，避免把自由度误当成收益。

## 5. MultiMax：论文、作者、代码与机制确认

### 5.1 身份确认

**[论文事实]** 确切论文是 **MultiMax: Sparse and Multi-Modal Attention Learning**，ICML 2024（PMLR 235），作者 **Yuxuan Zhou、Mario Fritz、Margret Keuper**。[PMLR 正式页面](https://proceedings.mlr.press/v235/zhou24g.html)，[PMLR 论文 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhou24g/zhou24g.pdf)，[arXiv](https://arxiv.org/abs/2406.01189)

**[论文事实]** 作者官方代码仓库是 [ZhouYuxuanYX/MultiMax](https://github.com/ZhouYuxuanYX/MultiMax)。实现中的 MultiMax attention 在 softmax 前调用分段 logit 调制器；核心实现可直接核查：[multihead_attention.py](https://raw.githubusercontent.com/ZhouYuxuanYX/MultiMax/main/multihead_attention.py)。

### 5.2 机制

**[论文事实]** 一阶形式先对每个 logit 做分段调制：

```text
sigma(x) = x
         + (1 - t_b) * max(b - x, 0)
         + (t_d - 1) * max(x - d, 0)

MultiMax(x)_i = exp(sigma(x_i)) / sum_k exp(sigma(x_k))
```

当 `t_b > 1` 时，低于 `b` 的小 logit 被进一步拉低；当 `0 < t_d < 1` 时，高于 `d` 的大 logit 之间差距被压缩，避免 softmax 只剩单一峰。论文的增强形式再加入二阶分段项，以提高调制灵活性。[论文第 4 节](https://arxiv.org/html/2406.01189v3#S4)

**[官方代码事实]** 官方 ViT/MHA 实现先算缩放点积，经 `SeLU`（Segmented Linear Unit）调制，再做普通 softmax；实现以每层共享于各 head 的少量标量控制区间和系数。[ViT 实现](https://raw.githubusercontent.com/ZhouYuxuanYX/MultiMax/main/vision_transformer.py)，[MHA 实现](https://raw.githubusercontent.com/ZhouYuxuanYX/MultiMax/main/multihead_attention.py)

**[论文事实]** 论文实验覆盖图像分类、语言建模和机器翻译，未提供股票横截面证据。[论文实验节](https://arxiv.org/html/2406.01189v3#S5)

**[推断] 不能把 MultiMax 写成“硬稀疏”。** 它最终仍对有限的调制后 logit 使用普通 softmax，因此理论上每个未 mask 权重都大于零；论文所说的 sparse 主要是概率质量高度压低/近似稀疏。若项目需要可审计的精确零边，entmax 或显式阈值更直接。

**[同名边界]** 2026 年 Google DeepMind 的 probe 论文也将一种 hard-max 聚合称为 MultiMax，但与 ICML 2024 的分段 softmax 机制不同，不能混用。[Building Production-Ready Probes for Gemini，第 3.2.1 节](https://arxiv.org/html/2601.11516v4#S3.SS2.SSS1)

**[本项目待验证假设]** 当股票间存在多个同等重要的行业/风格簇且小关系主要是噪声时，MultiMax 可能比 softmax 保留更多强模式，同时压低尾部；必须用支持质量、头间差异和样本外组合结果验证，不能凭 attention 图下结论。

## 6. DyT / Dynamic Tanh

### 6.1 已发表机制

**[论文事实]** *Transformers without Normalization*（CVPR 2025）提出 Dynamic Tanh：

```text
DyT(x) = gamma * tanh(alpha * x) + beta
```

其中 `alpha` 是可学习标量，`gamma`、`beta` 为逐通道可学习参数。作者用它替换 Transformer 中的 LayerNorm/RMSNorm，并在视觉、语言等任务上报告与归一化模型相当或更好的结果。[CVPR 正式论文 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf)，[arXiv](https://arxiv.org/abs/2503.10622)，[作者官方代码](https://github.com/jiachenzhu/DyT)

**[论文事实]** 作者明确将 DyT 描述为 normalization 的替换，而非一种新的 attention；论文也报告其对经典含 BatchNorm 的 ResNet 替换较困难，编译后速度优势尚不明确。[CVPR 正式论文 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf)

### 6.2 对本项目的边界

**[推断]** DyT 不会自动产生稀疏注意力、实现 top-p、分离多空信号或使最终分数天然更适合排序。最终预测头上单独使用 `tanh` 也不等于采用 DyT；DyT 的定义包括在归一化位置上的 `alpha`、`gamma`、`beta` 结构。

**[本项目待验证假设]** 仅在 softmax/entmax 等主模块已经稳定后，以其他条件不变的方式单独比较 LayerNorm/RMSNorm 与 DyT；不得与 attention map 和正负输出头同时替换。

### 6.3 当前 P6 单股票塔的归一化审计

**[本地代码事实] 归一化拓扑。** 当前代码与所选 P6 冻结源在这些位置一致：

- 输入投影：`Linear(30,128) + LayerNorm(128)`；
- 四个时间块：每块两个 pre-LayerNorm，加一对逐头 Q/K RMSNorm；
- 时间编码器尾部：一个 LayerNorm；
- `financial_return_v1` 读出前：一个 LayerNorm，再做 `F.normalize(..., dim=-1)` 的 L2 单位化。

合计为 **11 个 LayerNorm + 8 个 Q/K RMSNorm = 19 个可学习归一化模块**，另有一次无参数的最终 L2 normalize。[时间块](../src/quant_mvp/model.py#L155)，[AttentionEncoder](../src/quant_mvp/model.py#L312)，[金融读出](../src/quant_mvp/financial_return.py#L258)

**判断：位置符合 DyT 的适用对象，但目前结构本身不符合“无归一化”。** DyT 论文主张的是在这些 LayerNorm/RMSNorm 位置用 `gamma*tanh(alpha*x)+beta` 替换 norm。当前代码里的 `tanh(cs_gate)` 或其他残差门不是 DyT；SquaredReLU 只改变 FFN 中间激活，也没有改变上述 norm 拓扑。

**不能混删的两类缩放：**

1. 数据层先用训练前缀 `feature_mean/std` 缩放，再对每个日期的完整股票横截面做 z-score 和截断。这是 PIT 数据口径与截面可比性，不是 Transformer 内部 LayerNorm。[预处理实现](../src/quant_mvp/hierarchy_data.py#L157)
2. 读出前的 `F.normalize` 固定 embedding 的 L2 范数。它不是 DyT 论文直接替代的 LayerNorm/RMSNorm；若保留，DyT 对整体尺度的部分影响会被消掉，若删除，又同时改变表示几何。必须单独立项。

**[本项目待验证假设] 推荐两阶段 DyT 消融。** 第一阶段只做 `11×LayerNorm -> DyT`，保留 Q/K RMSNorm、输入数据缩放和最终 L2，明确称为“LN→DyT 局部替换”；只有该臂稳定后，第二阶段再替换 8 个 Q/K RMSNorm，并把“保留/删除最终 L2”做成独立因素。Q/K RMSNorm 直接控制 attention logit 尺度，风险高于普通 pre-LN，不宜首轮一起改。

## 7. `xCT` / `xCFormer` / `XCTransformer` 名称辨析

### 7.1 确有 XCTFormer，但拼写与问题中的三个候选都不同

**[论文事实]** 2026 年 TMLR 论文/预印本 **XCTFormer: Leveraging Cross-Channel and Cross-Time Dependencies for Enhanced Time-Series Analysis**，作者 Israel Zexer、Omri Azencot。它把多变量时间序列的 channel×time patch 展平成 token，使用 Cross-Relational Attention Block（CRAB）直接建模 cross-channel、cross-time pairwise dependencies；任务是通用时间序列预测、插补和异常检测，不是股票横截面排序。[arXiv](https://arxiv.org/abs/2605.18534)，[论文 HTML](https://arxiv.org/html/2605.18534v1)，[论文链接的官方代码](https://github.com/azencot-group/XCTFormer)

**[论文与官方代码事实]** CRAB 用可学习非布尔 mask，并以允许负权重的 AbsAct 替代 softmax。当前官方代码先从 attention scores 减去最小值使其非负，再乘可学习、可带符号的 mask；AbsAct 对每行做 `scores / (sum(abs(scores)) + epsilon)`。因此它是一个“有符号、按绝对值和定标”的注意力先例，不是正负股票预测双头。[XCTFormer backbone](https://github.com/azencot-group/XCTFormer/blob/main/layers/XCTFormer_backbone.py)，[论文 CRAB 说明](https://arxiv.org/html/2605.18534v1#S4.SS2)

**[边界]** 正确名称是 **XCTFormer**。论文没有把 `xCT`、`xCFormer` 或 `XCTransformer` 声明为别名；不得把这些拼写混用。官方仓库 README 若仍显示旧标题，应以当前 arXiv/TMLR 论文标题和代码实际实现交叉核对。

### 7.2 已确认的其他近似名称

| 名称 | 一手来源确认的含义 | 与本项目关系 |
|---|---|---|
| **XCiT** | Cross-Covariance Image Transformer；在特征通道维做 cross-covariance attention，对图像 token 数呈线性复杂度。[NeurIPS 论文集](https://proceedings.neurips.cc/paper/2021/hash/a655fbe4b8d7439994aa37ddad80de56-Abstract.html)，[arXiv](https://arxiv.org/abs/2106.09681)，[Meta 官方代码](https://github.com/facebookresearch/xcit) | 视觉架构；`cross-covariance` 不是股票横截面 `cross-sectional` 的同义词 |
| **ST-XCT** | Spatio-Temporal Cross-Covariance Transformer，用于神经视频压缩。[ETH 研究库](https://www.research-collection.ethz.ch/entities/publication/01aae1db-2aab-4c53-ba0a-c61368125675)，[Disney Research 论文 PDF](https://assets.studios.disneyresearch.com/app/uploads/2023/09/Neural-Video-Compression-with-Spatio-Temporal-Cross-Covariance-Transformers-Paper.pdf) | 视频压缩，不是股票模型 |
| **CrossFormer** | cross-scale attention 的视觉 Transformer。[ICLR 2022 OpenReview](https://openreview.net/forum?id=_PHymLIxuI) | 视觉架构，与 `xCFormer` 拼写相近但不是同名 |
| **X-Transformer** | 用 Transformer 做极端多标签文本分类。[arXiv](https://arxiv.org/abs/1905.02331)，[作者代码](https://github.com/OctoberChang/X-Transformer) | NLP 分类，不是横截面金融模型 |
| **XR-Transformer** | 多分辨率 Transformer fine-tuning，用于极端多标签文本分类。[NeurIPS 论文](https://proceedings.neurips.cc/paper/2021/hash/3bbca1d243b01b47c2bf42b29a8b265c-Abstract.html)，[Amazon Science](https://www.amazon.science/publications/fast-multi-resolution-transformer-fine-tuning-for-extreme-multi-label-text-classification)，[官方代码](https://github.com/amzn/pecos) | NLP 分类，不是横截面金融模型 |
| **xFormers** | Meta 的可组合 Transformer building blocks / 高效算子库。[官方仓库](https://github.com/facebookresearch/xformers)，[官方文档](https://facebookresearch.github.io/xformers/) | 工程库，不是单一 `xCFormer` 架构 |

### 7.3 本轮未确认的名称

**[检索结论]** 在本轮对 arXiv、OpenReview/正式论文集、作者 GitHub 和机构页面的精确名称检索中，未确认 `xCT`、`xCFormer`、`XCFormer` 或 `XCTransformer` 有一个可靠、唯一且与“股票横截面全局 Transformer”相符的一手来源。`xCT` 在其他学科还常指 X-ray computed tomography，缩写本身高度歧义。

这只是本轮检索边界，不是互联网全称不存在的证明。获得论文标题、作者、原始 URL 或仓库前，不应把这些词写成已知架构，更不应把 XCTFormer、XCiT 或 ST-XCT 的机制移花接木。若需要项目内部命名，`CrossSectionalAttention` 或 `CrossSectionalTransformer` 比这几个缩写更少歧义；这是命名建议，不是文献事实。

## 8. 建议的最小、可归因验证顺序

下列顺序是**研究设计建议，不是授权启动实验**：

1. **基准不变**：锁定现有周频数据、股票池、标签、切分、交易成本、随机种子集合和评价口径。
2. **先做零训练执行回放**：在现有 `mu_log` 上分别构造多头 `s` 与空头 `-s`，比较固定 K、固定温度 softmax 后的 hard top-p；锁定最小/最大持仓数，并报告每周实际 K、换手和成本。这里 top-p 只回答“可变持仓数有没有价值”，不回答跨股 Transformer 有没有价值。
3. **再测结构与稀疏性**：冻结或严格匹配现有单股编码器，比较参数量匹配的非跨股 SELF/MLP、一层稠密 softmax 横截面块、一层固定 `1.5-entmax` 横截面块。旧 M2 是稠密 softmax 的负向先验，不应省略它作为控制臂。
4. **只测输出符号**：主臂保留同一个可校准的 raw signed score，在组合映射时分别对 `s` 和 `-s` 做两侧归一；显式双预测头只有在加入 leg-specific 监督/约束并匹配参数量后再测。
5. **MultiMax 后置**：若 entmax 过度只保留单一行业/簇，再比较 MultiMax 是否能在压低尾部的同时保留多个强模式；不能把其近零权重记成精确删边。
6. **只测归一化**：前述选择稳定后，先做 `11×LayerNorm -> DyT` 的局部替换；Q/K RMSNorm 与最终 L2 分开处理。
7. **最后才测 soft-threshold / XCTFormer 式 signed attention**：仅当证据显示“强制分配质量”或“负关系表达”是实际瓶颈时加入，并保留残差旁路。

每一轮至少报告：

- 主要样本外指标及跨种子/跨窗口离散度；
- 分层与行业/规模/风格暴露；
- 换手、交易成本后结果和容量相关指标；
- 每头注意力熵、有效支持数、精确零比例/近零质量、全零行比例；
- 每周股票池大小变化和 mask 后的数值稳定性；
- 参数量、训练时间、峰值显存；
- 股票输入随机置换后的输出等变性测试。

## 9. 最终判断

**[推断]** 对本项目而言，最有证据支持、且归因最清楚的起始路线是：

```text
现有 P6 raw signed mu_log
    -> 先回放每侧固定 K vs hard top-p
    -> 一层置换等变横截面块：SELF/MLP vs softmax vs 固定 1.5-entmax
    -> 共享编码器、两侧分别映射仓位，而不是先拆成两个独立模型头
    -> MultiMax 与 DyT 分别后置做单因素消融
```

这条路线分别回答“可变持仓数是否有用”“跨股票关系是否有用”“精确稀疏是否有用”“多峰保留是否有用”。对当前项目，**可以研究横截面 Transformer，但不建议直接采用普通稠密版；首选研究臂是固定 `1.5-entmax` 的浅层集合块。** hard top-p、显式多空双路、signed soft threshold、XCTFormer 式有符号注意力和 DyT 都有可研究性，但对应不同问题；在同一版本同时加入会使任何正负结果都难以解释。

在项目完成锁定协议下的配对实验前，唯一可以确定的是机制与证据边界，不能确定的是周频样本外收益。
