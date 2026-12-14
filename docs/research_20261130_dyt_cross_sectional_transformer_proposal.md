# P6 DyT 与周度全截面 Transformer 设计提案

日期/时区：2026-11-30，Asia/Shanghai

状态：**design proposal / 未登记为执行协议 / 未启动训练或回测**

当前父模型：[当前研究组合 baseline](combination_baseline.md)中的 P6 Muon + SquaredReLU 单股主干

前置证据：[全截面 Transformer、稀疏映射与 DyT 一手来源调研](research_20261130_cross_sectional_transformer_evidence.md)

## 1. 本提案回答什么

本提案按用户澄清把问题拆成两个互不混淆的轴：

1. **单股票时间塔的归一化轴**：先核对当前 LayerNorm / RMSNorm 的实际张量形状是否满足 DyT 的逐元素广播条件，再设计分阶段替换。
2. **每周完整股票截面的关系轴**：普通 Transformer、正负关系、entmax / MultiMax / 可学习阈值和 top-p 只作用于同一周的完整股票集合，不进入单股票 40 周时间塔。

目标不是一次做出“DyT + 稀疏 + signed + top-p”的混合模型，而是建立能逐项归因的模块 seam 和实验顺序。

## 2. 当前 P6 单股票塔：形状审计

### 2.1 实际输入与展平方式

当前 `financial_return_v1` 接收：

```text
windows:   [B, N, L, F]
available: [B, N]
```

所选 P6 配置为：

```text
B = 16 个周截面/训练 batch
N = 580 只股票
L = 40 周
F = 30 个特征
d_model = embedding_dim = 128
n_layers = 4
n_heads = 4
head_dim = 32
```

模型先将股票维展平：

```text
[B, N, 40, 30] -> [B*N, 40, 30]
```

然后按 `encoder_chunk_size=580` 调用单股时间编码器。因此一次时间编码器调用的实际 leading shape 通常是：

```text
C <= 580
input = [C, 40, 30]
```

这里 `C` 只是股票样本批，不发生股票间注意力；单股塔仍独立处理每只股票。[输入检查与展平](../src/quant_mvp/financial_return.py#L234)

### 2.2 每个 norm 的准确形状

| 位置 | 数量 | 模块当前配置 | 运行张量形状 | 当前归一化维 | DyT 形状是否直接兼容 |
|---|---:|---|---|---|---|
| 输入投影后 | 1 | `LayerNorm(128)` | `[C,40,128]` | 最后一维 128 | **是**，`weight/bias:[128]` 可广播 |
| 四个时间块 `norm1` | 4 | `LayerNorm(128)` | `[C,40,128]` | 最后一维 128 | **是** |
| 四个时间块 `norm2` | 4 | `LayerNorm(128)` | `[C,40,128]` | 最后一维 128 | **是** |
| 时间编码器尾部 | 1 | `LayerNorm(128)` | `[C,40,128]` | 最后一维 128 | **是** |
| 金融模型读出前 | 1 | `LayerNorm(128)` | `[B*N,128]` | 最后一维 128 | **是** |
| 四层 Q RMSNorm | 4 | `_RMSNorm(32)` | `[C,40,4,32]`，随后转置为 `[C,4,40,32]` | 最后一维 32 | **形状是；实现需手工适配** |
| 四层 K RMSNorm | 4 | `_RMSNorm(32)` | `[C,40,4,32]`，随后转置为 `[C,4,40,32]` | 最后一维 32 | **形状是；实现需手工适配** |
| 最终单位化 | 1 | `F.normalize(...,dim=-1)` | `[B*N,128]` | L2 向量范数 | **不是 DyT 的直接替换对象** |

代码依据：[时间块 norm 与 Q/K RMSNorm](../src/quant_mvp/model.py#L155) · [编码器输入与尾部 norm](../src/quant_mvp/model.py#L330) · [最终金融读出](../src/quant_mvp/financial_return.py#L258)

总计：

```text
11 个 LayerNorm(128)
 8 个自定义 RMSNorm(32)
 1 次无参数 L2 normalize
```

### 2.3 是否满足 DyT 的替换条件

官方实现的 channels-last DyT 为：

```python
alpha  = Parameter([0.5])       # 每个 DyT 模块一个标量
weight = Parameter(ones(D))     # [D]
bias   = Parameter(zeros(D))    # [D]

y = tanh(alpha * x) * weight + bias
```

它只要求：

- 被变换的特征维是固定的最后一维；
- `weight/bias:[D]` 能广播到所有 leading dimensions；
- 调用者不依赖 LayerNorm 返回均值或方差。

当前所有 11 个 LayerNorm 都完全满足，`D=128`；8 个 Q/K RMSNorm 的张量也满足，`D=32`。因此结论是：

> **形状上全部可用 DyT，但第一阶段只应替换 11 个标准 LayerNorm。**

本地已用官方同形公式做只读 smoke test：`[580,40,128]`、`[580,128]`、`[16,580,128]` 和 `[580,4,40,32]` 四种张量均保持原 shape，前向值及 alpha 梯度均为 finite。该测试只证明广播和求导成立，不证明训练收益。

原因是官方 `convert_ln_to_dyt` 只递归替换 `nn.LayerNorm`；项目的 `_RMSNorm(32)` 是自定义模块，虽可按相同广播规则手工改造，但它直接控制 Q/K 的点积尺度，机制风险高于普通 pre-LN。[DyT 官方实现](https://raw.githubusercontent.com/jiachenzhu/DyT/main/dynamic_tanh.py) · [论文](https://arxiv.org/abs/2503.10622)

### 2.4 明确不替换什么

1. **数据层缩放不替换。** 训练前缀 `feature_mean/std`、同周横截面 z-score 和截断属于输入数据口径与 PIT 可比性，不是网络 LayerNorm。[预处理](../src/quant_mvp/hierarchy_data.py#L157)
2. **最终 L2 normalize 不和 D1 同时删除。** 它约束 embedding 几何，而不是做逐 token 的均值/方差标准化。
3. **SquaredReLU 不变。** 它只替换时间 FFN 的中间激活，和 norm 是不同变量。
4. **现有 `tanh(gate)` 不是 DyT。** 它是残差增益，没有逐通道 `weight/bias`，位置和职责也不同。

### 2.5 DyT 分阶段配置

| 臂 | 替换内容 | 参数变化 | 目的 |
|---|---|---:|---|
| `D0_NORM` | 当前 11 LN + 8 Q/K RMS + 最终 L2 | 0 | 原 P6 对照 |
| `D1_DYT_LN` | 11 个 LN → DyT；保留 Q/K RMS 与 L2 | `+11` 个 alpha | 官方形状最直接的主候选 |
| `D2_DYT_ALL_INTERNAL` | D1 再将 8 个 Q/K RMS → DyT(32) | 相对 D1 约 `+264` 参数 | 检验完整内部 norm-free；高风险后置 |
| `D3_DYT_NO_L2` | D2 再删除最终 L2 | 0 | 单独检验表示尺度/几何 |

当前 P6 checkpoint 的 parameter-like elements 为 756,144。D1 只增加 11 个标量，不存在容量解释。D2 使用官方完整 DyT 时，每个原 RMSNorm 从一个 `[32]` weight 变成 `[32]` weight、`[32]` bias 和一个 alpha，故 8 个模块合计多 264 个参数。

初始化固定为官方默认：`alpha=0.5, weight=1, bias=0`。可以复制旧 LN 的 affine weight/bias，但 **LN→DyT 没有函数等价的 checkpoint 转换**；主比较必须配对重训，不能把加载后立即输出接近当作要求。

优化器方面，DyT 的 scalar/vector 参数应继续走 AdamW fallback，与当前 norm 参数一致；不加入 Muon 矩阵白名单。

## 3. 全截面模块放在哪里

### 3.1 选择的 seam

新增一个深模块：

```python
CrossSectionRefiner.forward(
    z: Tensor[B, N, 128],
    available: BoolTensor[B, N],
) -> delta_raw: Tensor[B, N]
```

接口不暴露 Q/K/V、阈值、entmax 或 MultiMax 的内部细节；它只承诺：

- 每个 batch 元素只读取同一周的股票；
- 股票顺序置换后，`delta_raw` 同样置换；
- unavailable 股票输出 0，且不能影响 available 股票；
- 不读取未来标签、未来名单或股票槽位顺序；
- 输出是 P6 内部 `mu/s_ref` 坐标中的**截面 alpha 残差**，不是概率或仓位。

模块位置：

```text
单股 40 周窗口
    -> 当前时间编码器
    -> final_norm/DyT + 保留的 L2
    -> z [B,N,128]
       ├─> 当前 P6 market / industry / alpha 均值分解 -> mu_base
       └─> CrossSectionRefiner(z, available)          -> delta_raw

delta_alpha = delta_raw - 当周有效行业内均值(delta_raw)
mu_new      = mu_base + lambda_cs * delta_alpha
mu_log      = mu_new * s_ref
```

行业内中心化沿用当前 alpha 的识别方式，避免新增截面分支偷走市场和行业均值；第一版不改变 `scale_head`，因此 faithful NLL 的风险路径保持原样。[当前均值分解](../src/quant_mvp/financial_return.py#L281)

### 3.2 为什么不直接重写 z

第一版不使用 `z_cs` 替换全模型的 `z`，因为那会同时改变：

- 市场均值 `cm`；
- 行业均值 `cg`；
- alpha 均值；
- scale/risk head 输入。

只返回一个中心化 alpha 残差，能将问题收窄为“同周其它股票信息是否改善个股条件均值”。若这一步成立，再设计第二版 embedding update；首轮不扩大接口。

## 4. 推荐的普通 Transformer 对照

### 4.1 默认结构

```text
层数                 1
d_model              128（直接复用 z，不新增输入投影）
attention heads      4
head_dim             32
FFN hidden           256（倍率 2）
activation           GELU
attention mapping    softmax
norm                 pre-LayerNorm（普通 Transformer 对照）
dropout              0.1
股票位置编码          无
股票 ID embedding     无
同周行业 bias         无（首轮不加第二类信息）
self token            保留；记录对角注意力质量
padding mask          使用 available
causal mask           无；股票维没有先后顺序
```

一层已经让每只股票直接读取当周全部 580 只股票，关系图直径为 1。第二层只增加二阶重混合，周频独立日期少、已有 M2 负向先验，因此：

- **主规格固定 1 层**；
- 只有 1 层相对 SELF 控制在验证上稳定为正，才运行 2 层；
- 不计划 3 层及以上。

### 4.2 残差输出初始化

模块内部仍用标准 attention/FFN 残差，但最终只读 contextual update：

```text
h1 = TransformerLayer(z)
u  = h1 - z
delta_raw = Linear(128,1)(u)
```

这样最终头不能仅凭原始 `z` 变成另一个普通单股头。`delta_head.weight` 用很小的非零初始化（建议标准差 `1e-3`），`lambda_cs` 初始化 0.1 且可学习。不能把门初始化为精确 0：旧 M2a 已出现零门长期保持 bypass 的优化问题。[M2a/M2b](experiment_ledger.md#204-m2-跨股票-attentionm2a-inconclusive不是-kill)

### 4.3 参数预算

单层配置的精确参数量：

| 子模块 | 参数量 |
|---|---:|
| 4-head MHA (`d=128`) | 66,048 |
| FFN `128→256→128` | 65,920 |
| 两个 LayerNorm | 512 |
| Transformer layer 合计 | **132,480** |
| `delta_head:128→1` + `lambda_cs` | 130 |
| 单层完整截面分支 | **132,610** |

相对当前 756,144 参数 P6，单层增加约 **17.5%**。两层约增加 265,090，约 **35.1%**；这也是不把两层设为首轮默认的原因。

### 4.4 参数量匹配的 SELF 控制

仅比较 P6 与全截面块，无法证明收益来自跨股票信息。必须有仅读取自身 token 的控制：

```text
SELF branch 1: Linear(128,256) -> GELU -> Linear(256,128)
SELF branch 2: Linear(128,256) -> GELU -> Linear(256,128)
two pre-LayerNorm + identical dropout/residual/output head
```

该控制逐股票独立，参数量 132,352；加相同输出头和 gain 后为 132,482，与截面分支只差 128 个参数（<0.1%）。这符合项目已有规则：跨股分支必须和同容量 SELF 控制配对，而不能只比较原 P6。[研究经验](research_lessons.md#L51)

### 4.5 显存与日期分块

若 batch 中 16 个日期一次性显式保存 attention logits：

```text
[16,4,580,580] = 21,529,600 elements
FP32 约 86.1 MB；BF16 约 43.1 MB
```

softmax 可使用 SDPA；entmax、MultiMax 和 signed threshold 通常需要显式 logits。统一使用 `cross_stock_date_chunk=4` 时，单个 logits 张量约 21.5 MB FP32 / 10.8 MB BF16。日期分块是精确的，因为不同日期没有相互 attention。

## 5. 全截面 attention mapping 的对照顺序

所有以下变体使用相同 Q/K/V、层数、宽度、mask、FFN、输出头和损失，只替换 attention logits 到权重的 mapping。

### `C0_SELF`：参数量匹配、无跨股信息

回答“新增参数和非线性是否已经足够”。

### `C1_SOFTMAX_1L`：普通 Transformer 正式对照

```text
S = QK^T / sqrt(32)
A = softmax(mask(S))
Y = AV
```

它不是首选候选，但必须保留。旧 M2b 的一层稠密 softmax 在另一父模型上相对 baseline 为 -4.7 bp/周（t=-1.10）；新 P6 alpha-residual seam 与参数匹配控制是新识别内容，不能省掉 softmax 桥接。

### `C2_ENTMAX15_1L`：首选稀疏候选

```text
A = entmax_1.5(mask(S))
```

- 固定 alpha=1.5，不先学习 alpha；
- 产生精确 0；
- 参数量与 softmax 相同；
- 仍是非负、行和为 1 的关系权重，关系符号由 value/output 表达。

官方实现提供 1.5-entmax 的精确算法。[entmax 官方实现](https://github.com/deep-spin/entmax)

### `C3_MULTIMAX_1L`：多峰保留的后续候选

```text
A = softmax(sigma_piecewise(S))
```

只在 entmax 显示过度集中于单一股票/行业簇时启动。MultiMax 仍以 softmax 收尾，不会产生精确零；第一版使用官方二阶形式、每层共享 8 个标量，不做 per-head 扩张。[MultiMax / ICML 2024](https://proceedings.mlr.press/v235/zhou24g.html)

### `C4_SIGNED_THRESHOLD_1L`：有符号关系的后续候选

为保证阈值尺度有界，先将关系 logit 映射到 `[-1,1]`：

```text
R_ij = tanh(S_ij / temperature_h)
kappa_h = sigmoid(theta_h)                  # (0,1)
U_ij = sign(R_ij) * relu(abs(R_ij)-kappa_h)
A_ij = U_ij / (epsilon + sum_j abs(U_ij))
Y_i  = sum_j A_ij V_j
```

每头学习一个 `temperature_h` 和 `kappa_h`，4 头共约 8 个标量。该 mapping：

- 允许正负关系；
- 允许整行全 0，此时残差自然旁路；
- 不再是概率注意力；
- 有死区、阈值/温度补偿和全零塌缩风险。

因此它排在 softmax、固定 entmax 和 MultiMax 之后。关系权重的正负只解释为促进/抑制信息流，**不能直接解释为股票多空仓位**。

## 6. 全截面输出的正负信号设计

符号分解只发生在 `CrossSectionRefiner` 的输出头，不进入单股时间塔。

### `S0_RAW`：主规格

```text
delta_raw_i = Linear(u_i)
```

输出可正可负，随后行业内中心化并加到 P6 的 alpha。现有 faithful mean NLL 直接监督最终 `mu_log`，所以无需额外把 attention 权重变成负数。

### `S1_DIRECTION_MAGNITUDE`：显式符号后续消融

```text
direction_i = tanh(Linear_dir(u_i))          # [-1,1]
magnitude_i = softplus(Linear_mag(u_i))      # >=0
delta_raw_i = direction_i * magnitude_i
```

它把“方向”和“幅度”显示分开，但仍共享同一个全截面 encoder。第一版继续只监督最终 NLL，不额外加入方向 BCE；否则会同时改变标签与损失。若以后加入独立方向标签，必须另立协议。

### 不建议首轮使用两个独立 long/short encoder

```text
delta = softplus(head_long(u)) - softplus(head_short(u))
```

如果只监督差值，两个非负分量不可识别；而复制两个 encoder 会把参数量和信号结构混在一起。只有项目证据明确显示多空腿需要不同信息或不同监督时再做。

最终股票分数不统一做 `tanh(mu_log)`：对排序它不改变次序，对仓位幅度却会引入饱和。`tanh` 在本提案中只用于 DyT、显式 direction gate 或 signed relation mapping，各自职责明确。

## 7. Top-p 放在完整截面的执行层

top-p 不放进单股票模型。首轮也不作为 attention 的训练 mapping，而作为完整截面 `[B,N]` 分数到持仓集合的独立 allocator：

```text
long logits  =  mu_log / T_long
short logits = -mu_log / T_short

p_long  = softmax(long logits over available stocks)
p_short = softmax(short logits over available stocks)

分别按概率降序取累计质量首次达到 p 的最小集合
```

为和当前 Top20/Bottom10 对照，不允许集合大小无限漂移：

```text
K_long  clip 到 [10,40]
K_short clip 到 [5,20]
```

建议验证网格：

```text
p in {0.70, 0.80, 0.90}
T_long / T_short 先在验证上校准，使 p=0.80 的平均 K 接近 20/10
```

必须报告每周 K 分布、换手、行业集中度和成本。这里的 `p_i` 是截面归一化质量，不是“股票上涨概率”；top-p 只回答可变持仓数是否有用，不能证明 attention 去噪有效。

如果未来希望“整周没有足够信号就不配置某一侧”，softmax/top-p/entmax 都强制分配总质量，需要另加 cash/null token 或 gross-exposure gate；不在首轮范围。

## 8. 推荐实验树，而不是一次全因子组合

### 第一组：只验证 DyT 形状替换

```text
D0_NORM
D1_DYT_LN
```

保持无全截面模块、数据缩放、最终 L2、损失、优化器、预算和选轮政策不变。D1 通过后再运行 D2；D3 最后。

### 第二组：只验证全截面信息

全部使用原 `D0_NORM` 父模型：

```text
P6_BASE
C0_SELF
C1_SOFTMAX_1L
C2_ENTMAX15_1L
```

共同配置：1 层、d128、4 头、FFN256、raw signed output、相同 gain/init、原 faithful mean NLL + 现有 0.1 within-group pair loss。

判读关系：

- `C1 > P6_BASE` 但 `C1 <= C0`：不能证明跨股信息有效；
- `C2 > C1` 但 `C2 <= C0`：只能说明 mapping 改变有用，仍不能证明跨股信息；
- `C1/C2 > C0` 且配对方向稳定：才支持全截面关系有增量；
- `C1` 继续无效、`C2` 稳定为正：支持“稀疏关系而非稠密关系”的具体假设。

### 第三组：只在第二组出现信号后扩展

依次而非并行穷举：

1. winning mapping 的 2 层深度臂；
2. `S0_RAW` vs `S1_DIRECTION_MAGNITUDE`；
3. entmax 过度单峰时才跑 MultiMax；
4. 有强制分配/负关系证据时才跑 signed threshold；
5. D1 与 winning 截面模块组合，验证是否有交互。

不做完整 `DyT × depth × mapping × sign × top-p` 全因子网格，避免验证集多重选择和无法归因。

### 优化器约束

当前 Muon 白名单只选单股 `encoder.blocks.*` 中的二维矩阵。首轮保持这一事实：

- 原时间塔矩阵继续使用 Muon；
- 新全截面 Transformer/SELF 的全部参数走 AdamW fallback；
- DyT scalar/vector 走 AdamW fallback；
- 不在同轮扩展 Muon 白名单，否则又多一个优化器变量。

## 9. 实现前必须通过的测试

### DyT

1. `DyT(128)` 接受 `[580,40,128]`、`[580,128]`、`[16,580,128]`，形状不变。
2. `DyT(32)` 接受 `[580,4,40,32]`，形状不变。
3. alpha、weight、bias 梯度有限；AMP/BF16 下无 NaN/Inf。
4. D0 配置完全不创建 DyT，旧 checkpoint 严格加载、同输入逐位复现。
5. D1 的模块清单必须恰为 11 个 DyT、8 个 RMSNorm、1 个最终 L2。

### 全截面模块

1. 输入/输出分别严格为 `[B,N,128]`、`[B,N]`。
2. 随机置换股票维，同时置换 mask，输出按相同置换变化。
3. 添加 unavailable padding 股票不改变已有 available 股票输出。
4. unavailable 股票输出为 0；少于两个 available 股票时安全旁路。
5. 不同日期分块与未分块输出在容差内一致。
6. `C0_SELF` 改变其它股票输入时，本股票输出不变；C1/C2 应可改变。
7. entmax 产生可审计的精确零，mask 后无 NaN。
8. signed threshold 满足每行 `sum(abs(A))<=1`，并允许全零行。
9. disabled 配置下旧 P6 state dict、参数量和输出不变。
10. 保存/恢复必须包含新模块、optimizer、随机状态和 mapping 配置。

## 10. 配置与旧模型兼容

不复用旧 `hierarchy.py` 的 `cross_stock_layers` 名称；那组键属于旧 M2 模块，当前 `financial_return_v1` 也明确将其列为不兼容项。新增配置统一使用 `financial_cs_*` 前缀：

```yaml
model_type: financial_return_v2_cs

stock_norm_variant: layernorm       # layernorm | dyt_ln | dyt_all
stock_dyt_alpha_init: 0.5
stock_final_l2: true

financial_cs_layers: 0              # 0 | 1 | 2
financial_cs_heads: 4
financial_cs_ffn_mult: 2
financial_cs_dropout: 0.1
financial_cs_mapping: softmax       # softmax | entmax15 | multimax | signed_threshold
financial_cs_output: raw            # raw | direction_magnitude
financial_cs_gate_init: 0.1
financial_cs_date_chunk: 4
financial_cs_mask_self: false
```

兼容策略：

1. 保持 `financial_return_v1` 的验证规则和 state dict 不变；
2. `financial_return_v2_cs` 复用同一 P6 实现，只开放 norm/refiner seam；
3. 先做 `V2_BRIDGE`：`stock_norm_variant=layernorm`、`stock_final_l2=true`、`financial_cs_layers=0`，要求与 v1 同 seed 初始化、参数、前向、损失和更新逐项一致；
4. 只有 bridge 通过，D1/C0/C1/C2 才能归因；
5. `layers=0` 时其它 `financial_cs_*` 行为键必须保持默认或被拒绝，避免“配置写了但路径没启用”。

top-p 属于回放/组合 allocator 配置，不写入训练模型 config；它另存温度、p、K 上下限及验证锁。

## 11. 训练时必须记录的机制诊断

### DyT 诊断

- 每个模块的 alpha；
- `alpha*x` 的分布和 tanh 饱和比例；
- DyT 输出 RMS、均值和梯度范数；
- 时间块 attention logits 的 RMS，特别是 D2 的 Q/K 替换；
- 最终 L2 前后的向量范数。

### 全截面诊断

- 每头 attention entropy、有效支持数、精确零比例；
- softmax/MultiMax 的近零质量和 entmax 的真实零分开报告；
- 对角 self-attention 质量；若持续占主导，再预登记 `mask_self` 消融；
- signed mapping 的正/负绝对质量、阈值、温度和全零行比例；
- `RMS(lambda_cs*delta_alpha) / RMS(base_alpha)`；
- 每周股票数、行业集中度、参数量、训练耗时和峰值显存；
- 多头、空头、组合的毛/净收益、换手、成本、回撤及配对区间。

## 12. 文件与实现落点建议

若本提案获准进入实现，建议保持三个局部改动 seam：

```text
src/quant_mvp/normalization.py
    DynamicTanh
    make_feature_transform(kind, dim)

src/quant_mvp/cross_section.py
    CrossSectionRefiner
    Softmax / Entmax15 / MultiMax / SignedThreshold 内部 adapter

src/quant_mvp/financial_return.py
    只负责调用 refiner，并沿现有 effective group 做 delta 行业内中心化
```

测试分别放在现有测试目录中，调用者只需要了解 `CrossSectionRefiner(z,available)->delta_raw` 这一接口。attention mapping 是模块内部真实 adapter seam，因为至少有 softmax、entmax 两个实际实现；不把每个公式散落到训练引擎。

## 13. 最终建议规格

第一版实现目标固定为：

```text
单股 DyT 臂：
    只将 11 个 LayerNorm(128) 换成官方形状的 DyT(alpha_init=0.5)
    保留 8 个 Q/K RMSNorm(32)、数据 z-score、最终 L2

全截面主候选：
    输入 z [B,N,128]
    1 层、4 头、head_dim=32、FFN=256、dropout=0.1
    无股票位置/ID embedding
    普通 pre-LN softmax 为正式对照
    固定 1.5-entmax 为首选稀疏候选
    raw signed alpha residual，行业内中心化后加到 mu
    同容量 SELF 控制
    date_chunk=4

后置项：
    2 层、MultiMax、direction×magnitude、signed threshold、Q/K DyT、删除 L2
```

这套设计首先能回答两个干净问题：

1. 当前 P6 的标准 LayerNorm 在完全匹配的最后一维形状下，DyT 是否能独立替代它；
2. 在排除新增参数解释后，同周完整股票截面信息，尤其是固定 entmax 稀疏关系，是否对 P6 的个股 alpha 均值有增量。

本文件只描述结构与验证顺序，不授权训练、读取新测试结果或扩展现有队列。执行前需另写带数据、切分、seed、选轮锁、预算和停止条件的正式 protocol，并同步实验树。
