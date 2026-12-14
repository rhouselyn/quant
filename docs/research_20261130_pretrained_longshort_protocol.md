# 冻结外部股票表示接周频全多空 BCE

日期：2026-11-30，Asia/Shanghai。状态：planned。稳定 ID `pretrained-longshort`，输出 `outputs/pretrained_longshort_v1`。用户授权实现、启动训练并完成测试对照。父批为[443周新P6线性BCE](research_20261123_p6_linear_native_bce443_protocol.md)，默认组合对照为[当前baseline](combination_baseline.md)。外部来源及权重边界见[证据页](research_20261130_pretrained_embedding_longshort_evidence.md)。

## 固定问题与范围

检验在完全相同的周列表、信号名单、标签、增强、读出及执行下，冻结外部预训练表示是否优于本地向量和简单日线摘要。只训练组合方向 BCE；个股排序沿原P6线性五seed名单，避免混入名单变化。全部预登记臂均报告，不按历史收益选择模型、seed、阈值或追加容量。

沿父443训练周（2002-07-19—2017-12-15）、123验证周（2018-04-06—2020-12-18）、295历史周（2021-01-08—2026-10-09）。不增加或删除日期。信号篮子40多/10空，固定5%增强的663个变体、顺序、标签和周权重直接复用父native；无增强和固定5%两臂均保留。标签为 `mean(simple long40)+mean(simple short10)+.08/52 > 0`，缺失收益原法记平，标签成熟与原样本内名单限制继承。实际执行始终父P6线性L20/S10，正logit全多，否则全空。

## 输入和缓存

每个 `(decision_week, stock)` 从父Q1快照绑定的原始日线源提取截至当周决策日最近256个市场交易日。价格用原hfq OHLC，量额用原raw volume/amount。使用同一已知日历；停牌/缺失价格只向前延用，量额填0；窗口左端上市前缺口用窗口内首个已知价格作edge padding，并显式记录observed mask。不由未来标签过滤输入，不先编码全历史再切片，不读取决策周之后的日线。任何整窗无有效报价停止。

生成原始窗口、observed mask、日历stamp和每股6项尺度/质量摘要：末收盘log、20日平均量log1p、20日平均额log1p、20日收益波动、256日观测比例、末次报价陈旧度。附加尺度摘要按多/空腿各求mean/std，共24维；同周父e8缓存的原6维市场输入作为共同通道。每个特征源先用443个基础周所选股票拟合训练均值/std和PCA16（确定性randomized SVD，seed61130）；禁止用增强、验证或历史拟合。每腿对16维表示求mean/std/q10/q90，共128维，拼共同24+6维得到158维周输入；各输入最后仅用443基础周拟合标准化。

## 预登记表示与对照

8个来源，各用同一套三seed42/43/44读出；外部每种只有一个真实编码器，三seed仅是头初始化，不称三编码器：

- `local`：父native seed42的128维向量，使用同一新读出，作为同算法本地控制。
- `simple`：同256日日线的固定收益/波动/振幅/量额摘要，无预训练。
- `kronos`：Kronos-small，官方联合OHLCVA tokenizer，取 `decode_s1` 的最后历史context。
- `kronos_random`：同构tokenizer和backbone全部随机初始化（seed61130），同预处理和提取。
- `kronos_shuffle`：同kronos缓存，在每周基础及增强名单的股票并集中按seed61130与日期打乱股票对应，再按原篮子聚合；保留周公共信息，破坏个股对应。
- `chronos`：Chronos-2，逐股六变量OHLCVA作为一个独立任务；官方embed，取最后一个历史patch（排除REG和forecast两个token），拼接六变量状态。
- `chronos_random`：同Chronos-2架构全部重新初始化（seed61130），同输入和提取。
- `chronos_shuffle`：与kronos_shuffle相同规则，作用于chronos缓存。

模型锁：Kronos源码 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`；HF `NeoQuasar/Kronos-small@901c26c1332695a2a8f243eb2f37243a37bea320`、tokenizer `0e0117387f39004a9016484a186a908917e22426`；`amazon/chronos-2@29ec3766d36d6f73f0696f85560a422f50e8498c`；chronos-forecasting 2.3.2。FP32提取，eval模式，禁止动态换latest。Kronos按官方窗口均值/std+1e-5并clip[-5,5]；Chronos内部实例归一化，另保留共同尺度摘要。原始/负对照权重身份、配置、库版本及源码均入manifest。

## 训练、选择与恢复

统一头 `158→32→GELU→1`，Adam lr=.001、weight_decay=.01，100个全批更新；第11步起冻结第一层，后层继续。每个来源×0/5%×3seed，共48头4800步。每头以123验证周最低BCE选步、平局早优；每增强三头raw logit等权平均，阈值0。全部48头的验证锁提交后才生成历史logit和策略回放。PCA16、pooling、头宽度、步数和阈值不搜索。每头提交完整100步轨迹及所选权重；中断时仅可复用身份匹配的已提交整头，未完成整头从相同初始化重跑。提取按分块NPZ提交、可校验后续跑。

登记baseline旧473冻结信号、父native原式三头、固定50/50另作参考；它们不是同架构的纯表征控制。local新头是主要匹配控制。

## 验收与报告

提取前检查：单样本/批量一致、候选顺序不影响SELF、CPU/CUDA容差、重复确定性、未来行扰动不影响历史窗口、缺失/停牌规则和非塌缩。负对照的低秩如实报告，不能据此替换随机种子。检查输入观测率/陈旧度、标准化与PCA训练边界、全部来源标签/增强权重一致、BCE梯度和冻结断言、全部选择锁及平均logit。逐头质量、集成BCE/AUC/平衡准确率/判多率均保留。

交易沿父完整逐周账本：10bp/边+年券费8.35%，30bp/边+12%，真实持有天数、现金与漂移、受阻退出代理不变。报告全295周、截至2025、2024-07后子期、逐年净CAGR/累计/MDD/Sharpe/换手、毛收益及费用；按同周8周移动块5000次给出外部对local/simple/各自random/shuffle和登记baseline的增量区间，另双方同删最大1/3/5贡献周，仅列剩余累计。核对参考周账和独立费用/复利公式。

所有历史已读。Kronos预训练截至2024-06，上海为训练分布；原2018—2020验证及2021—2024H1历史存在预训练时间污染，选步只是旧方法兼容的探索性算法。2024-07后单列也不是新独立测试；Chronos预训练覆盖未知。不得把本批当严格历史OOS或自动升级baseline。若外部未超过local/simple，或随机/打乱同样好、少数周主导，停止扩模型、跨股group、拼接和微调；若有增量，只支持冻结后前瞻研究。

## 运行与完成

入口 `outputs/pretrained_longshort_v1/venv/Scripts/python.exe -u scripts/run_pretrained_longshort.py --run`；先运行 `--self-check`。本机RTX4060 8GB，沿共享 `outputs/dataset_v2/gpu.lock` 排队，FP32小批提取；CPU4线程训练头与回放。下载、提取、训练、回放各阶段独立state/日志，按实测吞吐估时。模型/输入/源码/配置SHA一致才恢复。全部48头、32个新政策（16信号×2费用）9440周与参考、指标/负对照和文档归档通过才complete。

原始权重及行情仅本机，未核异地备份。继承固定幸存池、回溯复权/行业、样本内本地主干表示及名单、资格/券源/开盘估值代理限制。未授权实盘部署、Git提交或推送。
