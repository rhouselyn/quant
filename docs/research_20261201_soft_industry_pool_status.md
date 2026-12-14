# P6 软行业注意力池化运行交接

2026-12-01 03:17 Asia/Shanghai 快照。协议固定行业内零初始化 bounded attention pooling × 截面行业残差 `lambda_g∈{0,1}` 的 2×2；等权两格复用父批，只新增两臂、seed42–44、每臂八轮，共 6 次训练。

当前 supervisor PID15764 处于 `waiting_predecessor`，严格等待 `outputs/dyt_cs_industry_v1` 的 PID36196。stderr 为空。实时核对 `outputs/dyt_cs_soft_industry_v1/state.json`、supervisor 日志、PID、全局 `gpu.lock` 和最终产物；本页仅是带日期快照。

实现增加 128 参数无偏置组内 scorer，全零初始化并以残差公式严格退化为均值池化；导出逐股行业池化权重，报告行业周有效样本数和塌缩率。33 个相关 CPU 测试通过；取得 GPU 后、任何训练前还必须通过完整宇宙 CUDA 前反向、均值桥接和 scorer 梯度门。

协议见 [research_20261201_soft_industry_pool_protocol.md](research_20261201_soft_industry_pool_protocol.md)，方法调研见 [research_20261201_soft_learnable_industry_evidence.md](research_20261201_soft_learnable_industry_evidence.md)。

2026-12-01 03:13 队列修复：恢复上游行业批时，本批原 PID4920 在其短暂进程空档提前进入 GPU 锁等待；尚未取得 GPU、未执行 preflight/训练。state、锁和日志已复制到 `recovery_queue_01` 后停止该等待进程并清理已归档死锁。`scripts/resume_dyt_cs_soft_industry_frozen.py` 只读取并核验既有 immutable manifest/frozen_source，再调用原 `run()`。恢复 PID39368 已处于 `waiting_predecessor`，明确等待活跃行业批 PID36196，stderr 为空。

2026-12-01 03:15 执行前修订：报告器机制诊断补过滤 unavailable/NaN/负组 ID 占位行；不改任何训练或评价口径。原 manifest/state/锁/日志保存在 `recovery_queue_02`，现行 manifest 更新报告脚本及协议自记录 SHA。PID39368 停止时仍为纯等待、未取得 GPU；恢复 PID15764 已重新明确等待行业批 PID36196，stderr 为空。

2026-12-01 13:16 依赖恢复：上游 industry 的 preflight 修复按 [恢复记录](research_20261201_dyt_cs_preflight_recovery.md) 更新了其 immutable manifest，soft 等待器的依赖身份门因此拒绝旧哈希，未训练。失败现场保存在 `recovery_queue_03`；仅把父 `input_manifest.json` 哈希同步到已验证的新值后，PID37032 已恢复为 `waiting_predecessor`，依次等待 industry 与正在训练的 follow-up，stderr 为空。

2026-12-01 16:22 无窗口恢复：本批此前因父 industry failed 被错误释放后缺 `specs.json`，仍为0训练。真依赖现只接受父批 `complete`，failed/halted/进程消失均转 blocked；5项依赖回归通过。本批不再保留独立等待 supervisor，由隐藏串行恢复器在 industry 双重 complete 后才启动。见 [运行时恢复记录](research_20261201_dyt_cs_runtime_recovery.md)。
