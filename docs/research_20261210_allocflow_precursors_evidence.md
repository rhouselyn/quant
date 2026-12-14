# AllocFlow 金融前置研究：引用、教师与基线的一手证据

日期/时区：2026-12-10，Asia/Shanghai。状态：complete（文献与少量公开代码静态核查）；非训练实验、非效果复现。

范围：沿 AllocFlow arXiv:2611.19937v1 的参考文献核实金融 alpha mining 与直接配置的关系；重点核查 AlphaGen、AlphaSAGE、AlphaAgent、R&D-Agent-Quant。未训练、未运行回测、未修改模型、队列或数据。按照任务边界，本页不研究 flow matching、Flow-GRPO、GRPO 基础，也不修改 INDEX、实验树或现有记录。

## 结论与实际引用关系

不能把同样以 Alpha 开头的论文排成一条代际链。逐项检索 AllocFlow v1 全部 63 条参考文献后，其金融 alpha 关联如下。这里的“基线”指 AllocFlow 作者在自己的加密货币实验中部署的比较对象，不是照搬各原论文的股市收益数字。[AllocFlow §2、§3.2、Table 1、Appendix B.1](https://arxiv.org/html/2611.19937v1#S2)

| 工作 | AllocFlow 中的直接引用 | 在 AllocFlow 中的角色 | 不能推导的关系 |
| --- | --- | --- | --- |
| AlphaGen，KDD 2023 | [55] | Table 1 基线；与 AlphaSAGE 各分配一半资金，合成 AgenticAlpha 教师 | 不是直接输出 AllocFlow 的神经网络权重，也不是预训练 action head |
| AlphaSAGE，ICLR 2026 | [6] | 同上；Appendix B.1/Table 8 展示两组教师 alpha | GFlowNet 的“flow”不等于连续动作的 flow matching |
| AlphaAgent，KDD 2025 | [51] | Table 1 外部 alpha mining 基线 | 不是主教师，也没有证据表明其 LLM 进入 AllocFlow 推理 |
| R&D-Agent-Quant，2025 | [25] | Table 1 外部因子/模型研究基线 | 全流程研究自动化不等于 bars-to-weights 神经策略 |
| AlphaForge | 未直接引用 | **间接方法来源**：AlphaSAGE §3.5 明说组合阶段沿用它 | 不应写成 AllocFlow 直接继承或基线 |
| AlphaStock、AlphaPortfolio | 未直接引用 | 相邻的直接组合学习背景 | 不应补写为 AllocFlow 的参考文献或受控对照 |
| AlphaFlow | 未直接引用 | 本轮未定位到可唯一对应的金融论文 | 名称有歧义，不能自行指定某个同名项目 |

因此，有证据的关系是“公式搜索及组合 → 教师策略行动 → AllocFlow 模仿与收益优化”，同时存在更早的“直接交易/配置学习”路线。AllocFlow 自己把后者接到 Moody–Saffell 2001 [36]、Jiang 等 2017 [19]、Li 等 2023 [23]、Zhang–Zohren–Roberts 2020 [58] 等；AlphaStock/AlphaPortfolio 不在这份直接引用集合中。该引用事实不等于断言那些旁系工作没有概念上的先行价值。[AllocFlow §1–2 与 References](https://arxiv.org/html/2611.19937v1#bib)

## AlphaGen：把“单因子好”改成“加入池后有用”

原始论文为 Yu 等《Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning》，KDD 2023。关键变化发生在**公式发现目标**：生成表达式进入线性组合池，组合模型重新优化，生成器以组合表现获得反馈。RPN token 序列构造公式，合法动作被屏蔽，LSTM 表示与 PPO 驱动搜索；优化的是预测信号的 IC，而非直接生成完整账户目标仓位。[原文 §3.1–3.4](https://arxiv.org/html/2306.12964v1#S3)

论文原生任务为中国 CSI300/CSI500 日线，六项输入 open/close/high/low/volume/vwap；标签为收盘到未来第 20 日收盘收益。训练 2009-01-01–2018-12-31，验证 2019，测试 2020–2021。§4.1 脚注注明行情来自 BaoStock，按 2023-01-15 调整因子作前复权。这些是该文设置，不能据此声称 AllocFlow 币圈实现用相同标签、池大小或复权过程。[原文 §4.1.1](https://arxiv.org/html/2306.12964v1#S4.SS1.SSS1)

| AlphaGen 原论文 Table 2 | CSI300 | CSI500 |
| --- | --- | --- |
| IC，10 次均值（标准差） | 0.0725（0.0105） | 0.0438（0.0064） |
| Rank IC，10 次均值（标准差） | 0.0806（0.0106） | 0.0727（0.0112） |

表中组合规模从 {10,20,50,100} 选取。投资模拟另加 Top-50/Drop-5：每日按信号排序，尽可能等权持有 50 股、每日最多换 5 股。因子质量和交易收益在该文仍是两个评价层次。[Table 2](https://arxiv.org/html/2306.12964v1#S4.SS2)、[§4.4](https://arxiv.org/html/2306.12964v1#S4.SS4)

官方仓库已扩展至 HARLA/LLM 等功能，因此“当前 master”不能自动代表 KDD 2023 冻结实现。本次读取 master SHA `259687e8f316994426416c530a94842a2fe6405e`（2026-06-04）的 README；其 `AlphaCalculator` 明确分别提供单因子、因子间和线性池的 IC/Rank IC，外部数据可通过适配器接入。这支持“可迁移公式搜索框架”，不证明迁移后的收益。[固定版本 README：Result Reproduction](https://github.com/ICT-FinD-Lab/alphagen/blob/259687e8f316994426416c530a94842a2fe6405e/README.md)

## AlphaSAGE：公式结构与多模态搜索，组合沿用 AlphaForge

一手版本：arXiv:2509.25055v3，2026-05-19；ICLR 2026 官方页面确认题名及作者。它针对序列表示、单峰搜索及稀疏反馈问题，用 RGCN 编码公式 AST；GFlowNet 的前向/后向构造策略通过 Trajectory Balance 学习按奖励采样公式，而非只推向单一最优公式。完成表达式的奖励组合绝对 IC、结构与行为对齐、相对既有池的新颖性，并加熵正则。[原文 §3.2–3.4](https://arxiv.org/html/2509.25055v3#S3.SS2)、[ICLR 官方记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/06115011841a8d500050261c0ac4b1e4-Abstract-Conference.html)

“dense”是作者的表述；§3.4 的总奖励公式定义在 completed alpha 上，不能仅凭摘要就断言每个未完成 AST 节点均有真实市场反馈。生成对象仍是**公式**，不是连续的联合仓位。§3.5 明说组合借用 AlphaForge：近期有效因子动态重选、线性回归重新配权，形成随时间变化的 Mega-Alpha。[原文 §3.4–3.5](https://arxiv.org/html/2509.25055v3#S3.SS4)

数据切分为：中国 CSI300/500/1000 训练 2010–2020、验证 2021、测试 2022–2024；美国 S&P500 训练 2010–2016、验证 2017、测试 2018–2020。Appendix D.1 说中国 CSI300/500 每日买入最高 20%、持有 20 天；美股做最高/最低各 10% 的 20 天多空。无风险收益设 0；IC/Rank IC 取绝对值。[§4.1](https://arxiv.org/html/2509.25055v3#S4.SS1)、[Appendix D.1](https://arxiv.org/html/2509.25055v3#A4.SS1)

| AlphaSAGE 原文 Table 1：自身结果 | IC | ICIR | Rank IC | Rank ICIR | AR | MDD | SR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CSI300 | 0.079 | 0.496 | 0.094 | 0.583 | 7.62% | −17.3% | 1.71 |
| CSI500 | 0.054 | 0.379 | 0.084 | 0.637 | 5.53% | −16.0% | 1.20 |
| CSI1000 | 0.076 | 0.582 | 0.096 | 0.736 | 7.62% | −20.3% | 1.33 |
| S&P500 | 0.052 | 0.493 | 0.038 | 0.382 | 19.47% | −4.2% | 6.32 |

来源：[Table 1](https://arxiv.org/html/2509.25055v3#S4.SS2)。**正文“所有相关指标均第一”的概括不宜原样复述**：CSI500 ICIR 的 0.379 低于 AlphaAgent 的 0.396；CSI1000 Rank IC 的 0.096 低于 AlphaQCM 的 0.107。组合收益指标领先不意味着每一列预测指标都领先。Table 12 的五种子结果也应与 Table 1 分开：CSI300 自身均值为 IC 0.073、AR 7.08%、MDD −18.5%、SR 1.50，而非把 Table 1 数值称作五种子均值。[Appendix E.7/Table 12](https://arxiv.org/html/2509.25055v3#A5.SS7)

### AlphaSAGE 公开代码核查边界

固定官方 SHA `517467a34909512a92d6e3139df54891957560de`（2026-02-26）。README 给出 `train_gfn.py` 与 `run_adaptive_combination.py` 两阶段入口，后者明确参考 AlphaForge；公开默认配置含池容量 50、RGCN 两层、隐藏宽度 128。[固定 README：Quick Start](https://github.com/BerkinChen/AlphaSAGE/blob/517467a34909512a92d6e3139df54891957560de/README.md)

静态核对发现，不能把该入口直接当作已复核的逐笔净收益账本：

- `run_adaptive_combination.py` 第 298 行标签为 `Ref(close,-label_days)/close-1`，第 512 行默认 20；第 250–264 行将横截面组合的标签收益除以 `label_days` 后计算 Sharpe/MDD。[固定代码](https://github.com/BerkinChen/AlphaSAGE/blob/517467a34909512a92d6e3139df54891957560de/run_adaptive_combination.py#L250)
- `_batch_ret_given_mask` 第 68–76 行只取最高 20% 的标签均值；虽计算 bottom indices，却没有用于返回值，该函数内未扣交易费。这与原文美股 top/bottom 10% 描述不一致。[固定代码](https://github.com/BerkinChen/AlphaSAGE/blob/517467a34909512a92d6e3139df54891957560de/src/alphagen/utils/correlation.py#L68)
- 回撤代码用 `1 + cumsum(ret)` 后除以滚动高点；论文 Eq.28 却写 `sum(1+R)`。两者均不能不加说明地认作标准复利 NAV。此处是待核对差异，尚未判定哪条路径生成了原文 Table 1。[固定代码第 138–157 行](https://github.com/BerkinChen/AlphaSAGE/blob/517467a34909512a92d6e3139df54891957560de/src/alphagen/utils/correlation.py#L138)、[论文 D.1/Eq.28](https://arxiv.org/html/2509.25055v3#A4.SS1)

公开代码时间早于 v3 修订，以上不足以否定报告结果；它足以要求复现时补齐实际运行版本和指标路径。SR 6.32 不应被转述为本轮核实过的、扣费可执行的净 Sharpe。

## AlphaAgent：LLM 假设、公式正则与反馈循环

AlphaAgent 的 idea/factor/eval 三 agent 分别提出金融假设、生成公式、执行评价并反馈；AST 相似性、语义一致性和复杂度约束试图减少重复/过拟合。最终仍要经过预测及选股交易规则，不能将“自主研究”混同为直接仓位策略。[原文 v2 §3.2–3.3](https://arxiv.org/html/2502.16789v2#S3.SS2)

原生 CSI500/BaoStock 与 S&P500/Yahoo 日线；训练 2015–2019、验证 2020。正文和 Table 2 的测试为 2021-01-01–2024-12-31，Table 1 则写 Testing 2021-01–2025-01，本页保留差异。新因子与四个基础 alpha 输入浅层 LightGBM，预测次日收益，Top-50/Drop-5。CSI500 买费 5 bps、卖费 15 bps；S&P500 仅卖费 5 bps。Table 2 的 **AR 是年化超额收益**：CSI500 11.00%、IR 1.488、MDD −9.36%；S&P500 8.74%、IR 1.0545、MDD −9.10%，不能与 AllocFlow 固定本金总净收益直接相比。[§4.1.2/Table 1](https://arxiv.org/html/2502.16789v2#S4.SS1.SSS2)、[§4.2/Table 2](https://arxiv.org/html/2502.16789v2#S4.SS2)

当前仓库 main 已是 CSI1000/Tushare/DSL 的研究工程；KDD 2025 论文实现位于 `legacy-main`，README 自称 official source 并说明基于 RD-Agent。引用当前主分支的数据日期来解释旧论文，是版本错配。[论文分支 README](https://github.com/RndmVariableQ/AlphaAgent/blob/legacy-main/README.md)、[本次 main SHA 对应 README](https://github.com/RndmVariableQ/AlphaAgent/blob/b42cb397025510da44355db9dcf278304321f589/README.md)

## R&D-Agent-Quant：协同搜索因子和预测模型

采用 arXiv:2505.15155v2（2025-09-25），避免漏掉 v2 的新增样本外表。研究阶段提出假设/任务，开发阶段由 Co-STEER 生成实现代码，评价分析反馈到下一轮；bandit 决定搜索方向。R&D-Factor 固定 LightGBM 优化因子，R&D-Model 固定 Alpha20 优化模型，完整系统联合搜索。输出通过 Qlib 预测和组合管道部署。[原文 §2–3](https://arxiv.org/html/2505.15155v2#S2)、[NeurIPS 官方页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ac5c2b6e423883cbcacbcccf88491b78-Abstract-Datasets_and_Benchmarks_Track.html)

主 CSI300 切分：训练 2008–2014、验证 2015–2016、测试 2017-01-01–2020-08-01。Table 1 完整 o3-mini 版本 IC 0.0532、ARR 14.21%、IR(SHR*) 1.7382、MDD −7.42%、Calmar 1.9150。ARR 按复利 CAGR 定义；v2 明说该 IR 基准设为无风险收益，因此数值等于 Sharpe。它与 AlphaAgent 的超额收益表及 AllocFlow 算术年化表不是同一列定义。[§3/Table 1](https://arxiv.org/html/2505.15155v2#S3)、[Appendix C.4](https://arxiv.org/html/2505.15155v2#A3.SS4)

v2 Table 2 另报 CSI500 和 NASDAQ100 的 2024–2025-06 样本外测试：完整 o4-mini 系统 IR(SHR*) 分别 2.1721、1.7737，MDD −6.56%、−6.34%；该表没有 ARR，不能补造。[Table 2](https://arxiv.org/html/2505.15155v2#S4)

执行口径仍有待复现澄清的原文歧义：§3 称 daily long-short，Appendix C.4.2 却描述 Top-50/Drop-5 留存，并同时写次日开盘卖出与收盘价成交；买费 5 bps、卖费 15 bps、最低 5 CNY。不能擅自选一种解释来宣称已复现。[Appendix C.4.2](https://arxiv.org/html/2505.15155v2#A3.SS4)

## AlphaForge 与两条旁系的最小辨析

AlphaForge 未被 AllocFlow 直接引用，但 AlphaSAGE §3.5 和 README 都明确接入它的组合阶段，所以它属于**可证的间接谱系**。其生成器由预测 surrogate 引导，另用动态重选/配权组合因子；原生 CSI300/500 测试 2018–2022，按年重训，第一轮训练 2010–2016/验证 2017/测试 2018，标签用次日起算的 20 日 VWAP 收益。不能用它的滚动股市实验给 AllocFlow 不重训币圈结果排序。[AlphaForge v4 Methodology、Experiments settings](https://arxiv.org/html/2406.18394v4#Sx3)

AlphaStock（2019）确有直接 RL 与注意力的赢家买入/输家卖出策略；AlphaPortfolio 亦有直接目标优化路线，但当前 NBER 版本为 2026 且保留更早工作版本说明。这二者在 AllocFlow v1 都未引用，本轮不将它们扩写成直接技术依赖。[AlphaStock 原文](https://arxiv.org/abs/1908.02646)、[AlphaPortfolio 作者工作论文记录](https://www.nber.org/papers/w35195)

## 跨论文不可比边界与未核实项

| 差别 | 对解释的影响 |
| --- | --- |
| alpha 公式、预测模型、完整权重动作不同 | 原论文 IC 领先不能证明共同账户下净收益领先；LLM 因子研究系统也不等于在线交易 agent |
| 股票日线/20 日标签/年度重训，对比小时永续/动态 universe | 资产、频率、测试日期、再训练机会和数据可得性均不同 |
| AR 超额收益、ARR CAGR、算术固定本金净收益混用 | 不可直接比较数值或拼“历代收益提升”图 |
| MDD 符号与财富定义不同 | 应在统一账本重算，不能仅取绝对值后视作同口径 |
| AlphaSAGE 公开评估路径未见扣费；另两文费用有明文 | 不可统一声称所有原论文都是扣费净回测 |
| AllocFlow 在其账本重部署基线 | 共同市场规则改善可比性，但仍是完整管道比较；IL→RL 和固定 backbone/head 对照更接近机制隔离 |

未核实：AllocFlow 对四个 mining 系统的全部 prompt、token/搜索预算、公式池、随机种子、版本、筛选/调参流程及确切冻结配置；AlphaSAGE 表格对应哪个实际代码/收益路径；股市各文 universe 的历史成分与全部数据可得性边界；AlphaAgent/R&D-Agent 的 LLM 预训练期对历史回测的潜在信息暴露。以上均不是已发现泄漏或不公平的判定，只是本次一手材料仍不足以完成的证明。

本轮没有启动任何训练、数据构建或评分任务；没有待恢复进程。笔记是原文阅读和限定文件的静态核查，所有业绩均为作者报告，未经本项目数据复验。
