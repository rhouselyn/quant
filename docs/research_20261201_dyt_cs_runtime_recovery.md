# DyT 截面三批运行时收尾失败与无窗口恢复

2026-12-01 13:46 Asia/Shanghai。状态：recovery registered。范围为 `dyt_cs_followup_v1 → dyt_cs_industry_v1 → dyt_cs_soft_industry_v1`；训练、数据、选轮和评价口径不变。

follow-up 的 `DYT_SELF seed42` 与 industry 的 `ENTMAX15_G05 seed42` 均完成8轮并原子写出 `training_state.pt`、`epoch_8.pt`、`resources.json`。两条训练命令随后在冻结 `run_weekly_architecture.py::log_trial()` 读取批次根 `base_dev.yaml` 时失败。父批 `dyt_cs_v1` 有该文件，但三个派生批的 prepare 未复制；因此错误属于训练完成后的批次元数据契约缺口，不是 GPU/OOM 或 checkpoint 损坏。恢复时上述两条完整训练必须跳过，不能重训。

修复为三批统一 `freeze_base_dev()`：从各自父批按字节复制并核验 SHA，prepare 将目标文件纳入 immutable manifest，run 在取得 GPU 前先物化并核对。回归测试先以6个 `AttributeError` 证明契约缺失；实现后精确复制与已有文件冲突拒绝共6项通过。另将 soft 的真依赖释放条件收紧为父批 `complete`；父批 failed/halted/进程消失时写 blocked，不再继续读取缺失 `specs.json`，新增5项回归通过。

恢复入口为 `scripts/run_dyt_cs_recovery_chain.py`。它只串行启动一个子批，按 follow-up、industry、soft 顺序要求 state 与 `report/complete.json` 双重完成；非零退出立即停止。worker 与子进程记录 PID及创建时间，heartbeat/日志写入 `outputs/dyt_cs_recovery_chain_v1`，stale worker lock 归档后再恢复；Windows 子进程使用 `CREATE_NO_WINDOW`。外层以隐藏 Windows 计划任务和 `pythonw.exe` 托管，配置失败自动重启和单实例，用户不需要保留命令框。

本次修订以新 manifest 哈希登记并引用本文件。旧失败 state、日志、8轮 checkpoint 和原 manifest 均保留；不覆盖任何训练产物。若修订后的 preflight、manifest 或报告门仍失败，恢复链保持 failed 并停止下游，不自动放宽检查。
