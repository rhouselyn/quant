# B0 DyT 与截面行业残差适配协议

日期：2026-12-04（Asia/Shanghai）  
批次：`outputs/b0_dyt_cs_adapter_v1/attempts/a001`  
状态：预检通过，等待集中 GPU worker；不读取 2021+ 历史结果作本批选择。

## 1. 研究问题

本批只回答两个从 P6 迁移到 B0 后仍可单独归因的问题：

1. `B0_DYT_SELF − B0_SELF`：在同一个逐股 SELF 残差分支下，把 B0 实际参与训练/打分的 LayerNorm 换成 Dynamic Tanh 是否改善验证表现？
2. `B0_ENTMAX_G1 − B0_ENTMAX_G0`：在同一个 1 层、4 头、固定 1.5-entmax 全截面残差分支下，保留跨行业残差是否优于只保留行业内残差？

不重跑旧 M2b。旧 B0 已经检验过 1 层稠密 softmax 全截面注意力，门实际打开约 10%，相对基线约 −4.7 bp/周；本批的新增识别内容是 DyT 的匹配 SELF 对照，以及同一稀疏残差的 G1/G0 分解。

## 2. B0 当前数学路径与 DyT 适配

B0 的单股时间编码为四层四头 Transformer，周截面张量进入模型时为 `[B,N,40,30]`，时间编码后的逐股表示为 `[B,N,128]`。配置虽然构造了 L-G-L-G-L 行业/市场关系层，但 `relation_gate_init=0` 且 `freeze_relation_gates=true`，因此这些层在当前 B0 中是严格恒等旁路。

源码实例化审计得到 22 个 `nn.LayerNorm`，`normalized_shape` 全部为 `(128,)`，均满足 DyT 对最后一维做逐特征仿射的形状条件。其中：

- 11 个位于时间塔（含 projector）；
- 1 个是最终打分前归一化；
- 10 个位于零门冻结的 L-G-L-G-L 关系层。

本批只替换前 12 个活跃归一化，不替换 10 个恒等旁路中的归一化。对输入 `x[...,128]`，DyT 为：

\[
\operatorname{DyT}(x)=\tanh(\alpha x)\odot\gamma+\beta,
\qquad \alpha_0=0.5,\ \gamma_0=1,\ \beta_0=0.
\]

这不是 LayerNorm 的 step-0 函数等价替换；配对的可归因性来自同 seed、相同 SELF 分支、相同训练预算和相同评价规则。关闭实验键时，新源码的 state dict、初始化张量和完整前向与冻结 B0 逐值相同。

## 3. 截面残差与行业分解

SELF 与 entmax 分支都读取时间塔输出 `z_t∈R^{N×128}`，只作用于打分路径，不改变 InfoNCE 返回的原表示。分支输出标量原始残差 `r_i`，初始标量增益为 0.1，残差头权重标准差为 `1e-3`，避免旧 M2a 的精确零门旁路。

对每周可用股票及其静态申万一级行业，令：

\[
\bar r_g=\frac{1}{|g|}\sum_{i\in g}r_i,
\quad
r_i^{within}=r_i-\bar r_{g(i)},
\quad
r_g^{industry}=\bar r_g-\bar r_M.
\]

最终增量为：

\[
\Delta s_i=r_i^{within}+\lambda_g r_{g(i)}^{industry}.
\]

- G0：`λg=0`，每周每行业增量均值严格为零；
- G1：`λg=1`，等于 `r_i−r̄_M`，保留原残差的全部排序相关信息，只删除共同平移。

B0 原有 `industry_exposure_weight=1.0` 保持不变。因此 G1 检验的是“跨行业残差能否在 B0 现有行业暴露惩罚下仍提供增量”，不能外推为无惩罚模型里的行业 alpha 检验。

## 4. 实验矩阵和阶段门

四臂均为 8 epoch，seed 42/43/44，父配置、数据、优化器和损失保持 B0 不变：

| 臂 | 归一化 | 残差映射 | λg | 角色 |
|---|---|---|---:|---|
| SELF | LayerNorm | 同容量逐股 MLP | 0 | DyT 控制 |
| DYT_SELF | 活跃 LN→DyT | 同容量逐股 MLP | 0 | DyT 候选 |
| ENTMAX_G0 | LayerNorm | 4 头 entmax15 | 0 | 行业内控制 |
| ENTMAX_G1 | LayerNorm | 4 头 entmax15 | 1 | 完整行业残差候选 |

先固定跑 seed42 四臂。使用冻结的 2018–2020 Q1 验证账本、L20、单边 10 bp、每臂按验证净 Sharpe 选单 epoch。某配对只有在 seed42 的 L20 `mean_bps` 与 Sharpe 增量同时为正时，才自动扩展对应 seed43/44；否则 43/44 写入明确的 `skipped_by_seed42_gate` 完成标记，不占用训练时长。

扩展后三种子确认门：平均 L20 bp 增量为正且至少 2/3 seed 为正。三种子不是三段独立市场，仅用于初始化稳定性。2018–2020 已是暴露的研究验证期；本批不据 2021+ 历史调参，也不在验证门前导出测试分数。

## 5. 预检与耐久执行

预检已经证明：

- 冻结 B0 的 22 个 LayerNorm 全为 `(128,)`；活跃替换数 12，冻结关系层保留数 10；
- 实验键关闭时，旧/新 state dict、随机初始化和合成完整前向逐值相同，旧 checkpoint 可 strict-load；
- G0/G1 同 seed 的所有初始权重逐值相同；
- G0 行业内均值为零，G1 等于原残差减市场均值；
- entmax 分支对股票排列等变，梯度有限且存在。

执行使用现有隐藏式 Windows Scheduled Task `QuantResearchWorker` 和集中队列，不启动可见命令框。attempt 冻结源码、配置、输入哈希、显式依赖和完成产物；GPU 作业支持从完整 `training_state.pt` 恢复。新批次排在当前已登记 GPU 工作之后，不打断正在运行的任务。

## 6. 产物与停止线

- 预检：`attempts/a001/preflight.json`
- 阶段门：`attempts/a001/gate.json`
- 训练：`attempts/a001/runs/`
- 验证分数与锁：`attempts/a001/{scores,selection}/`
- 汇总：`attempts/a001/report/{validation_metrics.csv,pair_summary.csv,complete.json}`

若配对未通过 seed42 阶段门，不补其它阈值、DyT 范围或 attention mapping；若三种子未确认，不导出 2021+ 历史分数，不把候选并入基线。
