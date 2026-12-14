# DyT/截面行业批 preflight 恢复记录

2026-12-01 13:12 Asia/Shanghai。`dyt_cs_followup_v1` 与 `dyt_cs_industry_v1` 均在取得 GPU 后、任何训练前的 preflight 失败；两批新增训练数仍为零。下游 `dyt_cs_soft_industry_v1` 因行业批尚无 `specs.json` 停止，也未训练。首轮 `dyt_cs_v1` 与旧 BCE 批已完整结束。

## 故障证据与边界

follow-up 的四个 seed42 模型实际加载自其 `frozen_source`。三个 `stock_norm_variant=dyt_ln` 臂均有 11 个 `DynamicTanh`；`ENTMAX15_SIGNMAG` 明确保持 LayerNorm，计数为 0。原检查器无条件断言四臂均为 11，因此只在第四个非 DyT 臂误报。修复改为由冻结配置决定期望值：DyT 为 11，否则为 0；模型、配置、训练预算和评价口径均不变。

行业 G0 桥原在 CUDA 上要求逐 bit 相等。连续两次运行同一份旧源码也出现非逐位差异：`alpha_log` 最大约 `9.1e-13`、loss 最大约 `2.4e-7`、梯度/一步更新最大约 `1.2e-10`；旧/新源码间差异不超过同一量级。根因是 CUDA 归约的浮点非确定性，不能用作 exact 断言。相同全量桥移到四线程 CPU 后，旧/新源码的初值、共享输出、loss、全部梯度和一次 HybridMuon 更新所有叶子逐 bit 相等。修复保留该 CPU exact 桥，并继续要求 G05/G1 在 580 股 CUDA 前向、反向及分解恒等式全部通过；没有放宽数值容差。

诊断产物保留在 `outputs/dyt_cs_industry_v1/parity_*`。恢复仅更新两个 preflight 脚本及各自 immutable manifest 中对应哈希并加入本记录；rule lock、冻结源码、配置、输入数据、控制产物和实验集合不变。恢复后仍按原顺序串行执行 follow-up → industry → soft-industry，任一门失败即停止对应批次。
