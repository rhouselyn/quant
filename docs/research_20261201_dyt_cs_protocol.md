# P6 DyT 与全截面 Transformer 首轮执行协议

2026-12-01 Asia/Shanghai。记录 ID `dyt-cs-v1`，planned；用户已授权按提案试验。父设计：[设计提案](research_20261130_dyt_cross_sectional_transformer_proposal.md)。产物 `outputs/dyt_cs_v1`，入口 `python scripts/run_dyt_cs.py --run`。

## 冻结范围

使用当前 P6 Muon＋SquaredReLU 配方，seed42/43/44，四个新臂各八轮，共12次训练；BASE复用相同seed现有主干、验证锁和历史分数。第一轮只检验 DYT_LN、SELF、SOFTMAX、ENTMAX15；不自动扩深度、符号头、top-p、MultiMax或Q/K DyT。

训练数据 BQ_F0_r2，fit_cutoff=2018-01-01；原训练1043周输入、train_end939，原有效训练锚点及成熟规则保持。完整验证2018–2020共153周，历史2021-01-08至2026-10-23共297决策周、末次退出2026-11-02；沿用 standard_v1 快照。所有历史已暴露，属于探索复检。不得使用未来标签筛推理候选。

参数：原四层单股塔d128/head4/lookback40/30特征，batch16、lr0.0008、wd1e-5、epochs8，faithful_mean_nll normal_log、组内pair权重0.1。原Muon隐藏矩阵白名单不变，截面与DyT参数走AdamW fallback。原数据z-score、Q/K RMSNorm、最终L2均保留。

DYT_LN只换11个LN(128)，alpha初值0.5。其余新臂只增加一层截面alpha残差：d128/head4/FFN256/GELU/dropout0.1、无股票槽位位置编码、date_chunk4；SELF是双MLP同容量控制，SOFTMAX为普通Transformer，ENTMAX15固定alpha1.5。输出头小非零初始化、gain0.1；先加到个股a再行业内中心化，原市场/行业与风险路径不改。

## 选择与评价

每臂seed多空分别按完整153周验证10bp净Sharpe选单轮，平局早优，边界平移三轮；raw-unit mu/density融合。全部12新锁冻结后才开始新历史评分。锁与分数校验沿用原评分脚本；同时报告共同epoch8验证指标与各自锁定选择，避免把选择系统差别当作纯固定轮次效应。

L20、S10、LS50各半资本，10bp+年借券8.35%，压力30bp+12%；沿用同一资格/流动性/现金/代理执行规则。按seed报告净CAGR、Sharpe、MDD、换手、逐年、配对周净差。DYT比较BASE，截面臂同时比较BASE和SELF。跨seed共用市场，区间按日期8周移动块5000次；不是独立市场重复。

通过条件：验证期DYT对BASE、截面候选对SELF的三seed周净差均值为正，至少2/3同方向，压力档不全面转负；否则停止扩展。历史结果只描述，不用于挑深度/阈值/seed。首轮不替换组合baseline或部署。

## 实现差异与验收

新版model_type为financial_return_v2_cs；无干预桥接须与旧v1参数/前向/损失/梯度/一次更新一致。运行合成CPU测试、实际P6冻结源桥接和CUDA前向反向后启动。新增模块自身股票置换、padding、空行、日期分块、SELF独立性、entmax精确零与隐式梯度检查必须通过。

第一版entmax使用40次二分阈值及隐式支持梯度，替代提案中的partial-sort实现；数学映射相同，FP32阈值数值容差下验证行和/稀疏/梯度。不得据此预称加速。每次训练由原管道输出metrics、完整training_state与epoch权重。首轮诊断保留验证NLL/RankIC、norm alpha及输出尺度；精细attention熵图在不改变模型的事后诊断阶段补充。

源码：复制optimizer_activation_v1冻结训练/评分管道，仅替换financial_return.py并新增cross_section.py；原冻结源不覆盖。所有执行依赖、配置、快照manifest与文件、协议、脚本及基线锁/分数绑定input_manifest，执行中复核。输出仅本机，未归档异地。

资源：共享outputs/dataset_v2/gpu.lock，单GPU串行，后台隐藏进程，完整stdout/stderr、state.json。按原每轮约280秒估计12×8轮约7.5小时，加完整验证/历史评分和回放预计8–10小时；以首轮实测修正。恢复命令相同，存在training_state即按原恢复管道续训；失败保留日志和状态，检查锁/PID后恢复，不能覆盖已冻结结果。

机器汇总由scripts/report_dyt_cs.py执行，报告weekly.parquet、metrics/yearly/paired CSV及complete.json；只有训练退出码、全部锁、历史分数与回放产物一致才写complete。本批不自动关闭本机或清理原产物。
