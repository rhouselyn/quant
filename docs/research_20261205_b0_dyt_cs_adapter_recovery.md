# B0 DyT 与截面行业残差恢复 a002

日期：2026-12-05（Asia/Shanghai）  
父批：[B0 DyT 与截面行业残差适配协议](research_20261204_b0_dyt_cs_adapter_protocol.md)  
恢复批次：`outputs/b0_dyt_cs_adapter_v1/attempts/a002`

## 故障事实

a001 的预检成功，但四个 seed42 作业均在训练入口约 12 秒内退出，`training_metrics.csv` 记录的共同原因是：

`Existing run preserved: .../runs/research_B0_<ARM>_F0_s42_a1`

恢复器在调用原训练入口前先执行了 `run.mkdir(...)`。原训练引擎把任何已存在的新 run 目录视为需要保护的存量运行，因而在真正创建模型、读取 batch 或执行 CUDA step 前拒绝启动。四个 run 目录中没有 checkpoint、`training_state.pt`、分数或选择锁；这不是模型损失、OOM 或验证失败，也没有形成可解释的研究结果。

## 修复

a002 从 a001 的冻结源码复制，唯一执行修复是：

- 对需要训练的作业，不再预先创建 run 目录，由训练引擎原子创建；
- 只有阶段门决定跳过 seed43/44 时，才创建目录并写入 `skipped_by_seed42_gate` 标记；
- attempt、job id、源码、配置、manifest、状态和产物全部改用 a002 独立路径；a001 的 failed/BLOCKED 状态保留，不覆盖、不伪装为成功。

模型、四臂定义、seed、8 轮预算、数据快照、验证口径、seed42 扩展门和停止线均不改变。a002 重新执行完整预检后才登记集中 worker。
