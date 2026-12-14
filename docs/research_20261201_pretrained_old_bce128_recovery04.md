# 旧 BCE 外部128投影恢复04：冻结源码续跑

2026-12-01 03:05 Asia/Shanghai。原等待进程 PID39940 在 02:19:43 后无进程、无新日志但 state 仍为 `waiting_gpu`；没有异常栈，推断为后台宿主生命周期结束，不能解释成训练失败。原 `supervisor.lock`、state 和日志已复制到 `outputs/pretrained_old_bce128_v1/recovery_04` 后才清理死锁；GPU 持有者 PID39392 未动。

直接重启根 runner 被输入身份门拒绝：并行截面研究已修改根 `src/quant_mvp/financial_return.py`，而本批 immutable manifest 仍绑定修改前 SHA。该文件不是 ProjectedLegPool/BCE 训练逻辑，但不能放宽整个 manifest。

恢复入口 `scripts/resume_pretrained_old_bce128_frozen.py` 只对这一条已知路径做显式重定向：根路径在 manifest 中期望的 SHA 必须与本批已有 `outputs/pretrained_old_bce128_v1/source/src/quant_mvp/financial_return.py` 完全相等；运行时先加载冻结 `quant_mvp`，其余每个输入仍逐项按原 manifest 核 SHA。恢复器跳过会重建 manifest 的 `prepare()`，从既有 immutable manifest、CPU头、窗口、审计和状态继续原 `run()` 后半段；训练臂、参数、473/123/295、708增强、选步、费用和输出不变。

恢复命令：

```powershell
outputs\pretrained_longshort_v1\venv\Scripts\python.exe -u scripts\resume_pretrained_old_bce128_frozen.py verify
outputs\pretrained_longshort_v1\venv\Scripts\python.exe -u scripts\resume_pretrained_old_bce128_frozen.py run
```

第二条仍等待同一个 `outputs/dataset_v2/gpu.lock`，不抢占当前 DyT。被身份门拒绝的直接重启日志保留为 `supervisor_recovery_04.log/.err.log`；冻结恢复器使用 `supervisor_frozen_recovery_04.log/.err.log`，不覆盖任一原件。只有原完整验收流程通过才可写 complete。
