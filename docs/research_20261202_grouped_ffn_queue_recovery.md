# P6 分组 FFN 队列恢复 a002

日期/时区：2026-12-02 Asia/Shanghai。状态：complete。父协议：[分组 FFN 单 seed](research_20261201_grouped_ffn_single_seed_protocol.md)与[AP 补充臂](research_20261201_grouped_ffn_ap_protocol.md)。最终判决见[完整结果](research_20261202_grouped_ffn_results.md)。

## 失败事实与判定

截至 2026-12-02 13:25，父批和 AP 的 CPU step-0 preflight 均为 `done`，三条 GPU 训练均未启动、目标 arm JSON 均不存在。原 `grouped_ffn_a001_industry`/`gmm` 仅以 `outputs/dyt_cs_soft_industry_v1/report/complete.json` 作为资源排序哨兵；该文件不是分组 FFN 的数据或模型依赖。上游 DyT 的12个模型已经训完，但恢复评分因运行期间版本化说明文档哈希变化而失败，因此排序哨兵不会出现。继续等待不会自动恢复本批。

冻结源码、配置、数据和三个 GPU job 的 input manifest 已重新只读核验通过。GPU 项目 lease 不存在，目标输出均不存在；因此不存在覆盖结果或重复已完成训练的风险。

诊断时直接调用 worker 的 `verify_job()` 发现该函数在长哈希期间会更新 job heartbeat，因此三个被核验的旧 job 曾留下 `running` 外观。核对这些记录的 worker PID 已退出、`child=null`、命令 payload/running/result 三类文件均不存在，证明没有进入 `run_job()`。a002 恢复器只对同时满足这四项的假运行状态放行；任何存活身份、子进程或命令文件都会拒绝替代。

## a002 恢复

使用 [register_grouped_ffn_recovery_a002.py](../scripts/register_grouped_ffn_recovery_a002.py) 创建新 job ID，不修改 a001 inbox、manifest、日志或命令：

1. `grouped_ffn_a002_industry`；
2. `grouped_ffn_a002_gmm`，仅排序在新 industry 后；
3. `grouped_ffn_a002_report`；
4. `grouped_ffn_ap_a002_train`，排序在新 GMM 后；
5. `grouped_ffn_ap_a002_report`。

两项已通过的 a001 preflight 直接复用。新 job 保留原冻结 cwd、命令、输入 manifest、输出、环境和 `resume_safe`，只移除失败上游的外部排序路径并重绑新 ID。五个从未启动的旧消费者写为 `BLOCKED` 且记录 `superseded_by`，防止上游未来补出 marker 后重复训练。

## 验收与边界

登记前回归信号必须因 `active_attempt.json` 不存在而失败；登记后同一 `check` 必须验证新 job digest、依赖图、旧 job 的被替代状态和 industry 的空 `order_after_paths`。正式完成仍要求五个新 state 均为 `done`、三条 arm JSON、两份报告和最终 complete marker 可读，不能用登记成功代替训练结果。

本恢复只推进用户已登记的行业、GMM+BIC 与 AP-gated 分组 FFN，不恢复或更改 DyT/industry/soft-industry 自身结果，不改变当前 baseline。

16:36验收：五个a002 job均为`done`、退出码0，行业、GMM和AP三条arm及两份综合`complete.json`均发布；GPU lease已释放给后续队列。恢复成功只证明执行完整，收益判决以结果页为准。
