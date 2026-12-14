# 软行业池化 preflight a2：确定性等价桥

日期：2026-12-03 Asia/Shanghai。状态：registered。父 attempt：`dyt_cs_soft_industry_v1`；新 attempt：`dyt_cs_soft_industry_preflight_a2`。训练、数据、配置、模型源码、选择、评分和报告口径均不变。

父 attempt 在0次训练时终止。`check_dyt_cs_soft_industry.py` 把旧/新 mean-pool 等价桥分别放入两个 CUDA 进程，并要求共享输出、损失、梯度和一次更新逐位相等。实际差异来自 CUDA `index_add` 原子归约顺序：最大 `mu_log` 差 `1.1641532182693481e-10`、loss差 `5.960464477539062e-07`；新旧代码的 mean 分支运算相同。相同桥改在 CPU 执行后两个控制臂均以 `rtol=0, atol=0` 通过。

a2 只将 G0/G1 零容差等价桥放到确定性 CPU 路径。随后仍在完整580股票 CUDA 路径检查两个 bounded-attention 新臂：零初始化、行业内权重和为1、最大权重比上界、有限前后向、第一步 scorer 梯度为0、更新后第二步梯度非零、128新增参数、优化器分组以及 `market+industry+alpha=mu` 恒等式。不能用容差放宽替代零容差桥，也不修改任何冻结模型输入。

执行使用独立 amendment manifest，包含父 input manifest、a2检查器、本恢复入口和本记录的哈希；父 attempt 的 manifest、state、日志及失败 parity 证据保留。只有 a2 preflight 为 pass 且父/补充 manifest 均匹配时才允许训练。
