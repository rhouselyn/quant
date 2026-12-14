# P6 截面行业分量运行交接

2026-12-01 03:12 Asia/Shanghai 快照。固定 G05/G1 各seed42–44、八轮，共6次新训；G0复用父批 ENTMAX15。当前 supervisor PID36196 为 `waiting_predecessor`，等待 `outputs/dyt_cs_followup_v1` 的 PID6436 完成 GPU 阶段后接同一全局锁。实时核对 `outputs/dyt_cs_industry_v1/state.json`、supervisor日志、PID、`gpu.lock` 和最终产物。

实现保持三层可识别性：截面行业内分量进入 alpha，截面行业分量按股票数全市场中心化后进入 industry；公共市场均值不进入本批。32个相关CPU测试通过。取得 GPU 后、任何训练前自动执行父 G0 完整桥接与两新臂580股CUDA前反向；失败即停止，不训练。

协议见 [research_20261201_dyt_cs_industry_protocol.md](research_20261201_dyt_cs_industry_protocol.md)。

2026-12-01 03:12 队列修复：上游 follow-up 在恢复旧 BCE 先来顺序时短暂写成 failed，本批 PID36124 因而提前进入 GPU 锁等待；它尚未取得 GPU、未执行桥接/preflight/训练。state、锁和日志已复制到 `recovery_queue_01` 后停止等待进程并清理已归档死锁。恢复入口 `scripts/resume_dyt_cs_industry_frozen.py` 只核验既有 immutable manifest/frozen_source 并调用原 `run()`，不重建源码、配置或实验集合。恢复 PID36196 已处于 `waiting_predecessor`，明确等待活跃 follow-up PID6436，stderr 为空。

2026-12-01 13:12 preflight 恢复：CUDA 上同一份旧源码重复运行也有 `1e-13` 至 `2.4e-7` 量级的归约非确定性，原逐 bit G0 桥因此误报。完整桥改到确定性 CPU 后，旧/新源码所有叶子逐 bit 相等；G05/G1 的 580 股 CUDA 前反向门保留。未放宽容差，未改模型、配置、预算或口径。证据与恢复边界见 [research_20261201_dyt_cs_preflight_recovery.md](research_20261201_dyt_cs_preflight_recovery.md)。

2026-12-01 16:22 无窗口恢复：`ENTMAX15_G05 seed42` 已完整完成8轮，原命令同样只在完成日志缺 `base_dev.yaml` 时返回非零。当前不另启等待 supervisor；隐藏串行恢复器将在 follow-up 双重 complete 后进入本批并跳过这8轮，非零退出会停止后续。见 [运行时恢复记录](research_20261201_dyt_cs_runtime_recovery.md)。
