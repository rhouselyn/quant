# 软行业与可学习行业机制：一手证据、项目适配与排队建议

日期/时区：2026-12-01，Asia/Shanghai  
状态：complete（文献与本地实现审计；本文未修改模型、配置或队列，未训练或回放）  
关联：[截面 Transformer 提案](research_20261130_dyt_cross_sectional_transformer_proposal.md) · [行业残差协议](research_20261201_dyt_cs_industry_protocol.md) · [行业中性一手核验](research_20261201_sector_neutrality_evidence.md) · [既有行业投影结果](research_20261115_model_extensions_results.md)

## 结论

当前最适合进入下一批的“软行业”不是从零学习行业归属，也不是把 `lambda_g` 直接变成一个自由标量，而是：

> **保留现有硬行业边界，只把行业表示从等权均值换成组内可学习、受限且可审计的 attention pooling。**

推荐的最小实现每个行业只增加一个共享的 `128 -> 1` 无偏置打分向量，共 **128 个参数**；打分向量零初始化时，softmax 权重严格均匀，模型前向严格等于当前算术均值池化。为防止小样本下单只股票垄断行业表示，建议把 logit 限制为 `tanh(w^T z_i)`，不再另学温度。该机制保持股票顺序置换不变，也不改变已有行业归属、市场项、alpha 的算术中心化或截面残差 `within/industry` 分解。

推荐在现有 `dyt_cs_industry_v1` 之后做一个可复用现有对照的 `2 x 2`：

| 行业池化 | 截面行业残差 `lambda_g=0` | 截面行业残差 `lambda_g=1` |
| --- | --- | --- |
| 等权均值 | 复用 `ENTMAX15_G0` | 复用 `ENTMAX15_G1` |
| 组内软 attention | 新训 `ENTMAX15_SOFTPOOL_G0` | 新训 `ENTMAX15_SOFTPOOL_G1` |

因此只新增 **2 臂 x 3 seed x 8 轮 = 6 次训练**。它同时回答：

1. 学习“行业内哪些股票更能代表行业”是否有增量；
2. 该增量是否依赖保留 Transformer 的跨行业残差；
3. 收益若变化，是池化主效应，还是池化与 `lambda_g` 的交互。

不建议当前排队的方向：

- **可学习 `lambda_g`**：现有固定 `0/0.5/1` 已是软收缩且可识别；自由门与上游残差头可相互缩放，门值不再等于可解释的行业贡献强度。
- **可学习损失权重**：若把非负行业惩罚系数和模型一起最小化，最简单的最优解就是把惩罚系数压到 0；必须做双层优化或另给目标，不能直接“让模型自己学”。
- **重新跑行业投影损失**：项目已经做过一次直接证据；概率指标略改善，但换手增加、扣费组合未改善。
- **DiffPool、Slot Attention 或无锚点 prototype 从零学行业**：需要额外聚类数、分配正则、标签对齐和稳定性控制，不能零初始化回到当前硬行业基线，周频样本下识别风险明显高于收益动机。
- **行业图 GAT/HATS**：能在硬邻接内学边权，但当前全截面 Transformer 已能学任意股票关系；在证据不足时再叠一个行业图层会把“行业先验”和“新增关系容量”混在一起。

这些判断是结构与证据优先级，不是未来收益结论。被引论文没有验证当前 A 股、周频、静态回溯行业、固定股票池、Top20/Bottom10、10/30 bp 成本与本项目损失。

## 1. 当前数学模型里已经有哪些“软行业”

### 1.1 当前行业表示是硬归属、等权池化

当前 `FinancialReturnModel` 对每个日期先把小于 5 只股票的行业、未知行业和负行业 ID 合并到 `OTHER`，再对每个有效组计算

\[
c_g=\frac{1}{n_g}\sum_{i\in g}z_i,
\qquad
c_m=\frac{1}{N}\sum_i z_i.
\]

`c_g` 同时进入：

- `industry_head([c_g,c_m])`；
- `state_projection(c_g)` 后的行业状态调制。

行业头输出再按股票数加权全市场中心化；alpha 仍在每个 `effective_group` 内做算术中心化。[当前实现](../src/quant_mvp/financial_return.py#L289)

这意味着本项目不是“只有手工行业平均”：行业归属和组均值是手工先验，但从行业表示到预测的非线性头、状态投影和增益已经可学习。新的 soft pooling 只替换 `c_g` 的组内等权规则，不推翻整个三层分解。

### 1.2 当前 `lambda_g={0,0.5,1}` 已是软行业收缩

已排队的行业残差批把截面 Transformer 输出 `r_i` 分成

\[
r_i^W=r_i-r_{g(i)},
\qquad
r_i^G=r_{g(i)}-r_m,
\]

并比较

\[
\mu_i=\mu_i^{base}+r_i^W+\lambda_g r_i^G,
\quad \lambda_g\in\{0,0.5,1\}.
\]

所以 `G05` 本身就是“部分行业保留”，而不是硬二选一。固定网格的优势是每个 `lambda_g` 都对应一个明确预测函数，验证集可直接比较；它的缺点只是不能在股票、行业或时点之间自适应。[冻结协议](research_20261201_dyt_cs_industry_protocol.md)

### 1.3 项目已经做过软行业损失，不应忽略负证据

`industry_projection_weight` 对每个监督日期的标准化误差 `e_i` 增加

\[
L_G=\frac{1}{2N}\sum_g n_g(\bar e_g-\bar e)^2.
\]

它不是硬中性化，而是连续地提高相对行业误差方向的训练权重；当前实现仍保留，默认权重为 0。[实现](../src/quant_mvp/financial_return.py#L374)

已完成的 `P4GROUP` 用权重 1 对照 `P4`，只有 seed42：

- 验证多头 NLL 从 `-1.4030` 改善到 `-1.4097`，RankIC 从 `0.0784` 升到 `0.0811`；
- 但验证 L20 CAGR 从 `14.44%` 降到 `10.76%`，LS50 从 `17.08%` 降到 `15.49%`；
- 已读历史 P4GROUP 相对 P4 的 LS50 周净差约 `-1.80 bp`，8 周块区间跨零；
- 历史毛收益近似，但换手从 `150.75%` 升到 `171.61%`，多付约 `2.09 bp/周` 成本。

[完整结果](research_20261115_model_extensions_results.md)只支持“该单 seed、该父模型、权重 1 没有显示组合增益”，不证明所有惩罚强度都无用。但它已经足以把“再试一个可学习行业损失系数”降到 soft pooling 之后：前者没有增加信息，还需要新增权重选择；后者改变的是行业表示的统计效率与代表性。

## 2. 一手方法证据

### 2.1 固定集合内的可学习 attention pooling

Ilse、Tomczak 和 Welling（ICML 2018）用

\[
z=\sum_k a_k h_k,
\qquad
a_k=\operatorname{softmax}_k\{w^\top\tanh(Vh_k)\}
\]

替换固定 mean/max pooling。论文明确把它定义为可训练、置换不变、权重和为 1 的加权平均。[PMLR 论文页](https://proceedings.mlr.press/v80/ilse18a.html) · [原文公式 7–8](https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf)

Set Transformer（ICML 2019）进一步用 Pooling by Multihead Attention（PMA）学习集合聚合；其补充材料证明，softmax dot-product attention 的 query 为零时，输出严格等于算术均值。[论文](https://proceedings.mlr.press/v97/lee19d.html) · [补充材料 Lemma 1](https://proceedings.mlr.press/v97/lee19d/lee19d-supp.pdf)

这些论文支持三个结构事实：

- 行业内股票是无顺序集合，聚合应置换不变；
- mean pooling 是 attention pooling 的可达特例；
- 学习权重可以在不改变组归属的前提下选择代表性成员。

它们没有研究金融行业，也没有证明 attention 权重等于经济贡献或因果重要性。本文推荐的单向量、bounded logit 版本是面向当前模型的低容量派生，不是对两篇论文的原样复现。

### 2.2 固定图邻域内学习边权：GAT、HATS

GAT 在预先给定的邻域内用共享 attention 学习不同邻居的重要性，并保持邻域顺序不变。[ICLR 2018 原文](https://openreview.net/pdf?id=rJXMpikCZ)

HATS 把这一思想用于股票关系图：先在同一关系类型的邻居内学习 state attention，再在关系类型之间学习 relation attention；论文实验还说明不同关系数据的效果会变化。[HATS 原文](https://arxiv.org/abs/1908.07999) · [作者代码](https://github.com/dmis-lab/hats)

这给“硬行业边界 + 软同行权重”提供了直接的股票建模先例。但 HATS 的任务、日频样本、关系图和评价与本项目不同；而且本项目已经有完整截面注意力，因此第一步只需学习一个行业 summary，不需要再加一层 peer-to-peer GAT。

### 2.3 预定义概念与隐藏概念：HIST

HIST 同时建模预定义股票概念、隐藏概念和个股信息。预定义概念先用概念下股票的市值权重聚合，再学习概念表示；概念到股票时使用基于相似度的 attention。隐藏概念则从个股 embedding 出发，用余弦相似度把股票连接到最相似的隐藏概念。[HIST 原文](https://arxiv.org/abs/2110.13716) · [作者代码](https://github.com/Wentao-Xu/HIST)

HIST 支持“手工概念不必是唯一关系结构”，但要准确区分：其隐藏概念连接步骤选择最相似概念，属于动态的硬连接，不是每只股票对所有行业的全软概率归属。它还同时加入 backcast/forecast、隐藏概念和个股模块，不能用其总结果给本项目某一软归属公式背书。

### 2.4 软聚类归属：DiffPool

DiffPool 学习节点到簇的软分配矩阵 `S`，并构造

\[
X'=S^\top Z,
\qquad
A'=S^\top A S.
\]

[NeurIPS 2018 原文](https://papers.nips.cc/paper_files/paper/2018/hash/e77dbaf6759253c7c6d0efc5690369c7-Abstract.html)

但原文也明确记录：只靠下游分类梯度时 pooling GNN 难训练、存在伪局部最优；因此增加邻接重建损失

\[
L_{LP}=\|A-SS^\top\|_F
\]

和逐节点分配熵正则，并报告同一超参数下运行间变异较大、link-prediction 辅助项能提高稳定性。[原文 §3.3](https://papers.nips.cc/paper_files/paper/2018/file/e77dbaf6759253c7c6d0efc5690369c7-Paper.pdf)

对当前项目，这意味着“学习软行业归属”不是只加一个 softmax：还必须先定义事前邻接、簇数、空簇、行业锚定、熵方向和股票生命周期处理。否则得到的是潜在簇，不再是可解释行业。

### 2.5 无监督 slot/prototype：Slot Attention、Set Transformer PMA

Slot Attention 用多个可交换 slot 与输入竞争，多轮执行 softmax、加权均值、GRU 和 MLP；slot 从共享可学习高斯分布采样，论文默认 3 次迭代，并使用 3 个 LayerNorm。[NeurIPS 2020 原文及 Algorithm 1](https://papers.nips.cc/paper_files/paper/2020/hash/8511df98c02ab60aea1b2356c013bc0f-Abstract.html)

Set Transformer 的多个 PMA seed 也可以输出多个簇参数，并在论文的高斯混合 amortized clustering 任务中使用。[PMA 原文](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf)

两者都适合“类别本身未知”的集合表示问题，但对当前项目有四个额外问题：

- slot/seed 的标签可交换，不能自然对应申万行业；
- 需要固定 slot 数或额外模型选择；
- 随机 slot、多轮更新、GRU/MLP 或多头参数不能精确桥接当前均值池化；
- 仅有收益/NLL 监督时，无法保证学到的是行业而非市场状态、风格或短期共振。

因此它们应是“若硬行业 soft pooling 有正证据后的潜在概念研究”，不是当前夜间队列候选。

## 3. 推荐实现：硬行业内的 bounded soft attention pooling

### 3.1 数学定义

对每个日期、每个当前 `effective_group`，保持现有股票 embedding `z_i in R^128` 不变，定义

\[
\ell_i=\tanh(w^\top z_i),
\qquad
a_i=\frac{\exp(\ell_i)}{\sum_{j\in g(i)}\exp(\ell_j)},
\qquad
c_g^{attn}=\sum_{i\in g}a_i z_i.
\]

固定：

- `w in R^128`，全行业、全日期共享；
- 无 bias：同一组所有 logit 加相同 bias 会被 softmax 消去，是不可识别参数；
- 无可学习 temperature：温度与 `||w||` 可相互缩放，也不可识别；
- `w=0` 初始化；
- 不加第二层 MLP、多头或行业专属参数；
- 小组与未知行业仍按现规则并入 `OTHER`。

`tanh` 使任意两只股票的 logit 差不超过 2，最大权重比不超过 `exp(2)≈7.39`。这不会消除集中，但比无界线性 logit 更符合“软行业代表”的目标，也减少一只股票把整个行业 prototype 劫持的风险。

### 3.2 为什么能严格桥接均值池化

当 `w=0`：

\[
\ell_i=0,
\quad a_i=1/n_g,
\quad c_g^{attn}=c_g^{mean}.
\]

因此同一旧参数下，`mu_log`、分解项、损失和旧参数梯度都应与 mean pooling 精确一致。新增 `w` 在初始第一个更新可能没有梯度：当前 mean heads 的最后线性层和 mean-state gains 都零初始化。最后头先离开零点后，`w` 才应获得非零梯度。这不是死门，但必须用“两次优化更新”测试确认，而不能只查第一步梯度。

### 3.3 严格限制改动 seam

只把当前

```text
cg = group_sum(z) / group_count
```

换成可配置的

```text
financial_industry_pooling: mean | bounded_attention
```

且仅让 `c_g_attn` 进入现有 `industry_head` 和 `state_projection(c_g)`。以下继续用算术均值：

- `c_m` 市场表示；
- alpha 的组内中心化；
- `r_g`、`r_i^W`、`r_i^G` 的 Transformer 残差分解；
- 行业头输出的股票数加权全市场中心化。

这样新臂回答的是“行业表示如何聚合”，而不是同时改变“什么叫行业内零均值”或“保留多少行业残差”。新增打分参数必须走 AdamW fallback，不扩 Muon 白名单。

### 3.4 必须输出的机制诊断

每个日期/行业至少保存或汇总：

- attention entropy 和 `entropy/log(n_g)`；
- 有效代表数 `ESS_g=1/sum_i a_i^2` 及 `ESS_g/n_g`；
- 最大权重、Top1/Top3 质量；
- `||c_g_attn-c_g_mean||`；
- 按行业规模分层的上述指标；
- `w` 范数、打分饱和比例；
- attention 权重与市值、个股 `mu`、波动的截面相关，仅作诊断；
- 原有多头、空头、组合的收益、成本、换手、回撤和行业暴露。

attention 权重不能被解释成股票 alpha 或最终仓位。若 ESS 持续接近 1、同一股票长期垄断，说明 soft pooling 已退化为近似选代表，应停止扩展，而不是事后调温度。

## 4. 推荐实验与停止线

### 4.1 训练臂

父规格固定为 LayerNorm、1 层 `d128/4 heads/FFN256`、ENTMAX15、raw scalar、Muon + SquaredReLU、faithful mean NLL、组内 pair 权重 0.1、seed42/43/44、每臂 8 轮。只增加：

| 臂 | 行业池化 | `lambda_g` | 是否新训 |
| --- | --- | ---: | --- |
| `MEAN_G0` | mean | 0 | 复用 `ENTMAX15_G0` |
| `MEAN_G1` | mean | 1 | 复用 `ENTMAX15_G1` |
| `SOFTPOOL_G0` | bounded attention | 0 | 新训 3 seed |
| `SOFTPOOL_G1` | bounded attention | 1 | 新训 3 seed |

`G05` 已由前批测试固定收缩，不在新池化批再扩一臂。先用两个端点得到主效应和交互；只有 soft pooling 通过，且前批显示 `G05` 明确优于两端，才另登记 `SOFTPOOL_G05`。

### 4.2 主比较

- 池化主效应（G0）：`SOFTPOOL_G0 - MEAN_G0`；
- 池化主效应（G1）：`SOFTPOOL_G1 - MEAN_G1`；
- 交互：

\[
(SOFTPOOL\_G1-SOFTPOOL\_G0)-(MEAN\_G1-MEAN\_G0).
\]

沿用父批完整 153 周验证、逐 seed 分腿选轮、best±1 三轮、同费用和共同日期配对；已读 2021+ 只作探索性复检。不得因 `MEAN_G1` 的历史结果好坏回头删除一个 soft-pooling 臂。

### 4.3 晋级与停止

建议冻结以下停止线：

- 若 `SOFTPOOL_G0-MEAN_G0` 与 `SOFTPOOL_G1-MEAN_G1` 在验证上都不是 2/3 seed 同向，停止 soft industry pooling；
- 若收益点估计改善但换手成本完全解释净差，记为表征/执行错配，不扩容量；
- 若 `ESS/n_g` 中位数过低或 Top1 质量持续贴近 bounded logit 可达上限，不事后放宽/收紧温度；
- 只有至少一个 `lambda_g` 端点在主费用和压力费用下方向一致、并且相对对应 mean 对照有可复现增量，才考虑多头池化、行业专属 query 或软归属。

## 5. 其它软方式的优先级

| 优先级 | 方法 | 是否建议现在排队 | 判断 |
| --- | --- | --- | --- |
| P0 | 固定 `lambda_g={0,0.5,1}` | 已排队 | 最可识别的行业残差软收缩；先读它的验证结果 |
| P1 | 硬行业内 bounded attention pooling | 是 | 128 参数、零初始化精确均值桥接、可形成复用对照的 2x2 |
| P2 | 组合层行业暴露二次惩罚 | 暂不占 GPU | 可做连续风险预算，但会改变 allocator/TopK/费用路径，应另做 CPU 回放协议 |
| P3 | 硬行业邻接 GAT/HATS | 否 | 与现有全截面 attention 部分重复，新增容量难归因 |
| P3 | 锚定硬标签的 soft membership | 否 | 需定义标签先验强度、跨行业泄漏、空簇及正则，无法精确桥接硬归属 |
| P4 | DiffPool / Slot / 多 prototype 潜在行业 | 否 | 高容量、标签置换、稳定性和识别问题；没有本地先验证据 |
| P4 | 对抗式去行业信息 | 否 | 目标默认把行业可预测性当干扰，与当前“行业可能有 alpha”的证据冲突 |

### 5.1 组合层软行业惩罚

若研究的是持仓风险而非预测表示，可在固定 score 后求解类似

\[
\max_w\; w^\top s-\gamma\|B^\top w\|_2^2-\text{turnover/cost},
\]

其中 `B` 为行业暴露。这比强制 `B^T w=0` 更软，也无需 GPU 重训。但它和当前离散 Top20/Bottom10、限额及代理成交不是同一个 allocator；必须固定候选、gross、费用和换手约束另做回放，不能把预测层 `lambda_g` 的结果直接当组合层证据。`gamma` 应在训练/验证前缀上锁定，不应在已读历史上调。

### 5.2 为什么不直接学习 `lambda_g`

若

\[
\mu=\mu_{base}+\lambda_g r^G_\theta,
\]

上游最后一层可把 `r^G` 放大 `c` 倍，门可缩小 `1/c` 倍，预测不变。即使把门限制到 `[0,1]`，内部仍有大范围尺度不唯一。门值因此不是可靠的“行业 alpha 占比”。要让它可解释，至少要固定 `r^G` 的尺度或加明确范数约束；这会再改变 NLL 与日期间尺度，不是当前固定网格的小改动。

若让 `lambda_g` 随股票、行业或日期变化，问题更严重：模型可把门当另一预测头，无法区分“该行业应少暴露”和“上游 residual 尺度改变”。先做固定网格与 soft pooling，再决定是否有足够证据承担这种自由度。

### 5.3 为什么损失权重不能朴素地一起学

设总损失

\[
L(\theta,\eta)=L_{main}(\theta)+\eta L_{industry}(\theta),
\qquad \eta\ge 0.
\]

如果 `eta` 也通过最小化同一个总损失学习，且没有额外约束，`L_industry>=0` 时梯度总会推动 `eta` 向 0。这只学会“关闭惩罚”，不是数据驱动地选择行业强度。可行替代是验证集双层优化、预注册固定网格，或把目标写成有约束的多目标问题；现有项目样本和已读历史下，固定网格更可靠。

## 6. 实现前验收清单

1. `bounded_attention` 的 `w=0` 权重逐组严格为 `1/n_g`。
2. 同一旧参数下，mean 与 zero-init soft pooling 的 `mu_log`、三项分解、风险、loss、旧参数梯度和一次旧参数更新一致。
3. 连续两次优化后 `w` 获得有限非零梯度，排除零初始化死路径。
4. 行业内任意股票置换只按相同置换改变股票级输出，行业 prototype 不变。
5. 改变行业 A 的股票不能改变行业 B 的 `c_g`；市场项和全截面 Transformer 影响另按原路径存在。
6. unavailable 股票、空组、`OTHER`、恰好 5 只的小组边界与当前 mean 规则一致。
7. `sum_i a_i=1`，权重非负有限；AMP/BF16 和 580 股 CUDA 前后向无 NaN/Inf。
8. disabled/mean 配置不创建新参数，旧 checkpoint 严格加载、参数量和输出不变。
9. 新参数进入 AdamW fallback，Muon 参数集合与父臂完全一致。
10. 保存/恢复包含 pooling 类型、`w`、optimizer、随机状态与机制诊断。

## 7. 证据边界

本页使用的外部证据均来自论文原文、会议页面或作者代码：

- Attention MIL：可训练、置换不变的加权平均；实验是 MIL 图像/病理，不是股票。
- Set Transformer：attention set pooling、均值特例与多 seed 聚类；实验不是行业预测。
- GAT/HATS：固定图邻域内学习邻居/关系权重；HATS 的市场、频率、关系和目标不同。
- HIST：预定义与隐藏股票概念的联合建模；总模型变化远大于本页建议。
- DiffPool：软分配、辅助邻接重建、熵正则和训练波动；原任务是图分类。
- Slot Attention：竞争式可交换 slot；原任务是视觉对象发现/集合预测。

论文只能证明这些机制可以构造和训练，不能证明它们在本项目提高净收益。项目侧最强的直接证据仍是：行业成分有可能包含 alpha；固定行业投影损失曾改善概率指标但没有改善扣费组合；当前 `lambda_g` 批正在直接检验 within/across 残差。因而下一步应保持低容量、可逆、精确桥接和少量配对对照，而不是一次学习新行业体系。

本文只新增这份研究笔记；没有修改训练代码、配置、实验树、状态或队列，也没有检查并宣称任何运行批次完成。若主任务采用 P1，须另写正式 protocol、同步 INDEX/台账/实验树并以实时进程和 GPU 锁核对排队位置。
