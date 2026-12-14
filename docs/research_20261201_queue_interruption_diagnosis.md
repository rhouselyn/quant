# 2026-12-01 队列中断诊断与耐久执行决策

日期/时区：2026-12-01 13:25 Asia/Shanghai  
状态：documented；用户决定后续长任务默认采用 [长任务耐久执行政策](durable_execution_policy.md)。  
范围：`dyt_cs_v1`、`pretrained_old_bce128_v1`、`dyt_cs_followup_v1`、`dyt_cs_industry_v1`、`dyt_cs_soft_industry_v1` 的 supervisor、preflight、锁和恢复链；不改变训练、数据或评价口径。

## 结论

反复出现的红灯主要不是 GPU 训练中途崩溃。首轮 DyT 与旧 BCE 均完整完成；后三批当时尚未训练。根因是本轮新批使用多个普通 Python supervisor 互相等待，并以状态文件和裸文件锁模拟队列，没有持久宿主、统一依赖状态机或自动恢复。一个上游 preflight 失败后，下游把 `failed` 当成等待结束并继续，导致一次故障在约87秒内表现为三个批次连续失败。

## 已核实时间线

| Asia/Shanghai | 批次 | 事件 | 性质 |
| --- | --- | --- | --- |
| 早期启动 | follow-up | Windows 上用 `os.kill(pid, 0)` 探测存活，首 supervisor 立即失败 | 平台兼容缺陷；未训练 |
| 02:19:43 后 | old BCE | PID39940 消失，无异常栈，state 仍为 `waiting_gpu`，supervisor.lock 残留 | 宿主/进程异常退出的高置信表现；缺少退出遥测 |
| 03:04–03:15 | 多批恢复 | 根工作区源码已被后续实验修改，直接 prepare 被 immutable identity 拒绝；各等待器需要冻结恢复入口 | 安全门合理，但恢复路径与可变工作区耦合 |
| 06:39:17–06:39:32 | follow-up | preflight 把非 DyT 的 `ENTMAX15_SIGNMAG` 也硬编码为11个 DyT | checker 缺陷；新增训练0 |
| 06:40:03–06:40:32 | industry | 上游 failed 后继续；CUDA 非确定性归约上要求逐 bit 相等而失败 | 状态机放大＋checker 缺陷；新增训练0 |
| 06:40:59 | soft-industry | 父 industry failed 后继续，读取尚不存在的 `specs.json` | 真依赖错误释放；新增训练0 |
| 13:15 | soft-industry 恢复 | 上游修订 manifest 后，旧父哈希被 identity gate 拒绝 | 安全门按设计工作；暴露原地修订缺少 attempt 版本化 |

历史红灯可由只读检查稳定识别：`waiting_gpu`/运行态 PID 已不存在、锁 PID 已不存在且 stderr 为0；preflight/级联错误分别保存在各批 supervisor recovery 日志。当前同类检查为绿：follow-up supervisor、industry 与 soft 等待器的 PID/锁一致。

## 根因排序

1. **非持久生命周期**：长任务由交互式 PowerShell/Codex 宿主或普通后台进程承载，没有系统级自动重启。当前 follow-up 的实测祖先进程链为 Python → PowerShell → Codex → ChatGPT。
2. **分散状态机**：每批自己等待、抢锁和解释上游状态。industry/soft 的等待函数在 `failed` 或 PID 消失时返回；soft 同时又真实依赖父批产物，因而必然级联。
3. **裸锁无 lease**：`exclusive()` 只排他创建文件；异常退出时 finally 不执行，锁没有 heartbeat、进程启动时间或子进程/CUDA 核验，恢复只能人工判断。
4. **恢复与可变工作区耦合**：冻结 batch 存在，但通用重启会重新走 prepare 或绑定当前根源码；并行开发导致正确的身份门拒绝，恢复入口临时增加。
5. **preflight 缺少真实配置覆盖与确定性边界**：硬编码模块数、CUDA bit-exact 均未在入队前被相应回归测试捕获。

## 安全门与真正故障的区分

manifest 哈希不符时停止、preflight 未过时不训练，是正确行为，不能通过关闭校验解决。错误在于 checker 的假设、父 manifest 原地修订和失败后的依赖释放方式。正确结果应是当前 attempt `failed`、真正消费者 `BLOCKED`、修订以新 attempt 重提；不应让下游读取缺失产物或覆盖旧证据。

## 已作决定

- 当前 follow-up 已通过修订后的全宇宙 CUDA 门，13:25 正在 `DYT_SELF seed42` 第5/8轮；industry 与 soft 等待进程存活、stderr 为空。为避免新增风险，不迁移当前链。
- 当前链若再次中断，恢复前先建立符合耐久政策的新 attempt；不再临时启动多个等待 supervisor。
- 当前链结束后，所有新增训练、评分、数据构建和依赖流水线默认使用单一集中 worker、系统宿主自动重启、冻结 attempt、显式依赖、lease 锁和完整恢复验收。
- 现有 `weekly_followup_queue.py` 作为实现起点；其原子状态、heartbeat、`BLOCKED` 和 attempt 语义可复用，但系统宿主、lease/进程树和崩溃接管测试补齐前，不把它宣称为完全耐久。

## 证据

- `outputs/pretrained_old_bce128_v1/recovery_04/{state.json,supervisor.lock,supervisor.log,supervisor.err.log}`：等待进程消失、零异常栈和残留锁，仅本机。
- `outputs/dyt_cs_followup_v1/supervisor_queue_recovery_02.*.log`：follow-up preflight 时间及错误，仅本机。
- `outputs/dyt_cs_industry_v1/supervisor_queue_recovery_01.*.log`：industry preflight 时间及错误，仅本机。
- `outputs/dyt_cs_soft_industry_v1/supervisor_queue_recovery_02.*.log`：缺失父产物的级联失败，仅本机。
- [preflight 恢复记录](research_20261201_dyt_cs_preflight_recovery.md)：checker 的最小复现、确定性 CPU 桥和恢复边界。
- `scripts/run_p4_muon_seeds.py` 的 `exclusive()`、`scripts/run_dyt_cs_{industry,soft_industry}.py` 的 `wait_predecessor()`：锁和依赖状态机实现。

限制：宿主退出事件没有操作系统级退出码或崩溃转储，因此 PID39940 的具体外部终止源只能判为“与宿主生命周期结束一致”，不能进一步断言是哪一个 UI/终端事件触发。
