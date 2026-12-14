# P6 软行业注意力池化协议

记录 ID：`dyt-cs-soft-industry-v1`。状态：queued。登记：2026-12-01 Asia/Shanghai。父实验：[截面行业分量](research_20261201_dyt_cs_industry_protocol.md)。一手方法边界见 [软/可学习行业证据](research_20261201_soft_learnable_industry_evidence.md)。用户明确授权调研并把合适方案排入现有 GPU 队列；本批在父实验完成后运行，不插队、不改变任何已冻结批次。

## 问题与最小机制

当前 P6 以静态行业标签把当周有效股票分组，并用等权均值构造行业表示：

\[
\bar z_g=\frac{1}{n_g}\sum_{i\in g}z_i.
\]

本批不学习行业归属，只学习同一硬行业内哪些股票更能代表行业。新增一个无偏置线性打分器，共 128 个参数：

\[
u_i=\tanh(w^\top z_i),\qquad
\pi_i=\frac{\exp u_i}{\sum_{j\in g(i)}\exp u_j},\qquad
c_g=\sum_{i\in g}\pi_i z_i.
\]

实现使用数值等价的残差形式

\[
c_g=\bar z_g+\sum_{i\in g}(\pi_i-1/n_g)z_i.
\]

`w` 全零初始化，所以首个前向严格退化到现有均值池化，同时保留对 `w` 的梯度。偏置在组内 softmax 中不可识别，因此不设置。`tanh` 使任意两只股票的 logit 差不超过 2、最大权重比不超过 `exp(2)≈7.39`。行业标签、小行业合并规则、市场均值、原 P6 市场/行业/个股头和风险路径全部不变。本批学习的是“行业代表权重”，不是新行业分类。

## 2×2 对照与预算

固定 LayerNorm、1 层 d128/4 头/FFN256 ENTMAX15 截面分支、raw scalar、Muon＋SquaredReLU、faithful mean NLL、行业内 pair 权重 0.1、seed42/43/44、每臂八轮。比较池化方式与截面行业残差保留端点：

| 行业汇总 | `lambda_g=0` | `lambda_g=1` |
| --- | --- | --- |
| 等权均值 | 复用 `ENTMAX15` | 复用 `ENTMAX15_G1` |
| 可学习组内 bounded attention | 新训 `ENTMAX15_SOFTPOOL_G0` | 新训 `ENTMAX15_SOFTPOOL_G1` |

只新增 2 臂 × 3 seed = 6 次训练。固定 `lambda_g` 而不学习它，避免截面残差尺度与门值互相补偿造成不可识别；`0.5` 不进入本批，若 attention 端点有独立增量再考虑预注册补点。DyT、sign-magnitude、MultiMax、top-p、软聚类、行业 token、图网络和额外深度均不混入。

## 数据、选择与评价

完整继承父批的 BQ_F0_r2 训练快照、预处理、静态行业 ID、小行业合并、153 周验证、历史评分、标签成熟、候选名单、L20/S10/LS50、代理成交、费用与借券假设。每 seed 多空分别按验证期 10bp 净 Sharpe 选单轮，平局取早，再取 best±1 三轮；所有 6 个新锁冻结后才对已读历史评分。

主比较是同一 `lambda_g` 下 `SOFTPOOL−mean`，分别报告三 seed、共同日期均值、8 周移动块区间、固定 epoch8 验证、换手、两腿与 30bp/12% 压力。`lambda_g=0/1` 间比较只作交互诊断，不用已读历史回头选门值。

模型逐股票导出 `industry_pool_weight`。每个行业周报告：

\[
N_{eff,g}=\frac{1}{\sum_{i\in g}\pi_i^2},\qquad
R_{eff,g}=N_{eff,g}/n_g,
\]

以及最大权重。若验证期超过 25% 行业周满足 `R_eff<0.25`，记为权重塌缩；即使收益点估计为正，也不直接晋级，须先做独立预注册的温度/熵约束复检。本批不根据诊断临时调温度或加正则。

## 判决与停止线

- 若两个 `lambda_g` 下 attention 相对均值的三 seed 周净差均值均不为正，或任一看似改善不足 2/3 seed 同向，则停止该方向。
- 若仅一个端点通过，保留该端点为候选，不补看历史后再挑 `0.5`。
- 若两个端点均有值且交互明显，下一批才允许预注册固定 `lambda_g∈{0,0.5,1}` 的 attention 对照。
- 不因本批结果删除原行业头，也不把 learnable membership、DiffPool、Slot Attention 或无锚定原型自动排队。

历史 2021+ 已暴露，只作探索性复检。固定存活池、回溯行业、代理成交和假设券费限制继承父批，论文中的集合/图学习结果不构成本项目周频收益证据。

## 执行、依赖与产物

输出：`outputs/dyt_cs_soft_industry_v1`。入口：`python -u scripts/run_dyt_cs_soft_industry.py --run`；CPU/完整宇宙 CUDA 与均值桥接：`scripts/check_dyt_cs_soft_industry.py`；报告：`scripts/report_dyt_cs_soft_industry.py`。

依赖顺序：`dyt_cs_v1` → `pretrained_old_bce128_v1` → `dyt_cs_followup_v1` → `dyt_cs_industry_v1` → 本批。supervisor 只在父批结束后竞争全局 `outputs/dataset_v2/gpu.lock`。冻结源码、配置、输入 manifest、规则锁、对照 manifest、验证锁和最终报告必须交叉一致；只有 `report/complete.json`、state、进程退出和日志同时通过才可写 complete。当前工作树有用户/既有研究未提交改动，本批以冻结源码哈希而非 Git commit 作为代码身份。

### 执行前修订 1（2026-12-01 03:15 Asia/Shanghai）

训练尚未开始、GPU preflight 尚未执行时，发现评分 parquet 会保留 `available=false`、`effective_group=-1`、池化权重 NaN 的占位行；原报告器的机制诊断未先过滤这些行，最终报告必然失败。只在 `pooling_diagnostics()` 增加 `available=true`、有限权重且有效组 ID 的过滤；训练、配置、数据、选择、分数、回放和判决不变。原 input manifest、state、锁和日志保存在 `outputs/dyt_cs_soft_industry_v1/recovery_queue_02`；现行 manifest 更新报告脚本 SHA，并同步更新用于自记录本修订的协议 SHA，实际代码变化仍只有报告脚本一项。该修订不读取验证或历史收益。

