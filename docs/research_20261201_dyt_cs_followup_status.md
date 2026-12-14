# P6 DyT/稀疏截面/符号增量运行交接

2026-12-01 03:11 Asia/Shanghai 快照。父批 `outputs/dyt_cs_v1` 正在训练 seed44；此前已有 `pretrained_old_bce128_v1` 等待同一 GPU。本批当前 supervisor PID6436 为 `waiting_predecessor`，明确等待旧 BCE PID36228 取得并释放 GPU 后接锁。实时状态必须交叉检查本批 `state.json`、supervisor日志、PID、`gpu.lock` 和最终产物，不能只看本页。

固定四个新臂、seed42–44、每臂八轮，共12次：DYT_SELF、DYT_ENTMAX15、ENTMAX15_SIGNMAG、DYT_ENTMAX15_SIGNMAG。复用父批 BASE/DYT_LN/SELF/ENTMAX15 作对照。31个相关CPU测试通过；CUDA全尺寸前反向在取得GPU锁后、任何训练前自动执行，未通过则整批失败且不训练。

本批不包含行业替代、第二层、hard top-p、MultiMax或Q/K DyT。协议见 [research_20261201_dyt_cs_followup_protocol.md](research_20261201_dyt_cs_followup_protocol.md)。

启动记录：首个 supervisor PID35596 在进入 GPU 等待前因 Windows 不支持 `os.kill(pid,0)` 立即失败；未取得 GPU、未训练、未产出选择或分数。改用 Windows 只读进程句柄探测后重新冻结输入并重启。

既有 `pretrained_old_bce128_v1` 等待 supervisor 后续退出但恢复 watchdog 仍存活；本批在父批运行期间继续等其恢复，不与它争抢。若父批最终 complete/failed 时该前序仍无活跃 supervisor，本批才直接进入全局锁等待，防止陈旧状态造成整夜空转。

2026-12-01 03:11 队列修复：旧 BCE 的等待进程短暂消失并写成 failed 时，本批 PID19816 已提前进入 GPU 锁等待。为恢复原先来顺序，在确认其尚未取得 GPU、未执行 preflight/训练后，将 state/锁/日志复制到 `recovery_queue_01`，停止该等待进程并清理已归档死锁。直接重启会因并行行业实验后根 `cross_section.py` 与本批冻结副本不同而被身份门拒绝；改用 `scripts/resume_dyt_cs_followup_frozen.py`，只读取并核验既有 immutable manifest 与 frozen_source，不重建源码或配置。恢复 PID6436 已处于 `waiting_predecessor`，明确指向活跃旧 BCE PID36228；新 stderr 为空，原先来顺序恢复。

2026-12-01 13:12 preflight 恢复：旧 BCE 完成后，本批在任何训练前因检查器把非 DyT 的 `ENTMAX15_SIGNMAG` 也硬编码为 11 个 DyT 而失败；实际三个 DyT 臂均为 11、该臂为 0，且均从 frozen_source 加载。仅将期望计数改为读取冻结配置，未改模型、配置、预算或口径。证据与恢复边界见 [research_20261201_dyt_cs_preflight_recovery.md](research_20261201_dyt_cs_preflight_recovery.md)。

2026-12-01 16:22 无窗口恢复：`DYT_SELF seed42` 已完整完成8轮，原命令只在完成日志读取缺失 `base_dev.yaml` 时返回非零。修订与证据见 [运行时恢复记录](research_20261201_dyt_cs_runtime_recovery.md)。当前由隐藏计划任务 `Quant-DyT-Recovery-20261201`、`pythonw` 和单一串行恢复器托管；已完成8轮不会重训。恢复器正在等待共享 GPU lease，当前持有者为 `multiview-a003`；heartbeat 正常，无新增可见命令框。
