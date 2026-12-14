# 旧40/10任务的外部embedding与可学习128维投影

记录ID：pretrained-old-bce128-v1；2026-12-01 Asia/Shanghai；状态：planned。
用户要求：保留原BCE、原40/10名单标签和473训练周，Kronos/Chronos只替换股票表示，不做PCA；信号同时指导旧股票组合和当前baseline。
父批：[固定旧任务换向量](research_20261119_bce_old_roster_vectors_protocol.md)、[外部表示首轮](research_20261130_pretrained_longshort_protocol.md)。

## 冻结范围

- 直接复用 outputs/bce_old_roster_vectors_v1 的 common_baskets.csv、dates.json 和 old_s42/43/44_data.npz：473训练周2001-11-23至2017-12-15；123验证周2018-04-06至2020-12-18；295历史周2021-01-08至2026-10-09。不得删除早期30周。
- 输入和监督均为原40多/10空，顺序不变；原价格标签、缺失收益记零规则、borrow阈值0.08/52完全沿用。二值标签为 gap>0。固定增强复用原708变体及权重：236/473启用周，每周三个固定变体，共5%损失权重，base/变体权重和473。禁止重新抽样。
- 原始旧向量三编码器seed42/43/44分别best3/2/6，仅原头初始化seed与各自编码器seed配对。外部每种只有一套冻结权重，三seed42/43/44只表示读出初始化，不能当三个独立编码器。
- 外部日线窗口及权重沿用前批钉住版本：每个决策日及以前256交易日，hfq OHLC、原始volume/amount，停牌mask及既定价格前填/左补规则。Kronos-small 512维最后历史状态；Chronos2六通道各768维最后历史patch拼接4608维。只复用(date,symbol)完全相同的缓存，缺少的逐股补编码；不得用未来收益筛名单。
- 权重revision、数据SHA、复用缓存SHA、实际依赖源码/环境在本批input_manifest.json登记。基础模型预训练时间污染限制继承：Kronos截至2024-06，Chronos语料时间边界不明；所有验证及历史已读，非独立OOS。

## 模型、对照与预算

四家族 × 无增强/固定5% × seed42/43/44 =24头、2400 full-batch更新：

1. old：原128维输入及原129维LegPool(False)，严格重训复现父批六头。
2. old_adapter：原128维输入 → 可学习Linear(128,128)，恒等权重/零偏置初始化 → 原LegPool；检查新增适配层本身影响。
3. kronos：512 → 可学习Linear(512,128) → 原LegPool。
4. chronos：4608 → 可学习Linear(4608,128) → 原LegPool。

各坐标统计只用473 base训练周全部50股票拟合，FP32 mean/std+1e-6，side也按原算法标准化。先标准化外部股票向量，adapter输出拼接原标准化side；无PCA、无额外激活、无新增norm、无额外统计/市场通道。先按seed初始化原LegPool，再初始化adapter，保证原核心初始化一致。外部adapter采用PyTorch Linear默认初始化。

原LegPool完全不改：129→32投影，各自40/10均值池化，LayerNorm，32→64→32 GELU残差，LayerNorm，64→1。Adam lr0.001、weight_decay0.01，100步。f10解释明确：新增adapter及原proj都学前10步，第11步一起冻结，后续层继续；原old对照只冻结原proj。每头取123周验证BCE最低步，严格小于更新、最早并列；三头原始logit均值，阈值0全多/全空。无测试选轮、调阈值或追加候选。

CPU4线程运行old与old_adapter；共享 outputs/dataset_v2/gpu.lock 排队后FP32 CUDA编码/外部头训练，不中断已有DyT队列。记录设备差异；不将CPU/GPU微小数值差当表征差。单头检查点完成后可恢复，无锁不得评分测试；所有24头验证锁齐后才推理历史。

## 执行与评价

同一方向信号分别接：旧选股器20/10交易篮子，以及登记baseline P6+Muon+SquaredReLU五seed排名集成+原线性精排的L20/S10。训练仍是旧40/10，没有改成新名单原生监督。旧book使用既有equiv_init回放；新book使用replay_p6_linear_frozen_bce的固定名单与执行器。原old全多空两费档逐周必须复现；当前baseline原固定5%需复现60.01/33.45%年化。

主表：两book、四家族、两增强、10bp/8.35%和30bp/12%年借券费；满资本全多/全空，开盘/融券代理、漂移换手和受阻代理沿父口径。列年化、MDD、Sharpe、换手、分腿与费用；概率BCE/AUC/准确率；逐年、截至2025、2024-07后描述；同增强old及old_adapter配对8周块5000次区间和删最强1/3/5增量周。分期不是恢复独立测试。

验收：名单/日期/标签/权重逐项相等、窗口因果、缓存身份与有限性、同股票自表示、adapter初始恒等控制、f10后张量冻结、旧六头参数/完整曲线复现、验证锁完整、295周费用/指标独立复算。历史点估计改善不足以升级baseline；即便最好也只记探索性候选。完成24头及双book回放即停止，不追加超参/随机外部/打乱扩展（前批已有负对照，但接法不同，不可宣称本批已控制）。

命令：`outputs\pretrained_longshort_v1\venv\Scripts\python.exe -u scripts\run_pretrained_old_bce128.py run`；输出：outputs/pretrained_old_bce128_v1；结果文档另写。代码、模型、数据与环境在prepare冻结，GPU耗时由首块估计，队列等待单列；预计窗口准备数分钟、CPU头数分钟、两外部补编码约1–3小时、外部头数分钟及回放验收数分钟，不含DyT占卡等待。失败保留日志和已有产物，修复登记后按同命令恢复；已锁产物不覆盖。
