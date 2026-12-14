# DyT 截面恢复链主机重启与冻结文档漂移事件

日期：2026-12-03 至 2026-12-04 Asia/Shanghai。状态：complete。父记录：[原冻结恢复协议](research_20261201_dyt_cs_runtime_recovery.md)。本记录不属于三个训练批次的冻结 input manifest。

## 主机异常重启

Windows System 日志记录：主机在 2026-12-01 23:11:02 后异常关闭，2026-12-02 01:50:26 重新启动；EventLog 6008 明确标记上次关闭异常。原 recovery worker PID 19888 与 follow-up supervisor PID 26940 同时消失，`followup.log` 没有正常 finished 行，批次的 `supervisor.lock` 与共享 `gpu.lock` 留有死亡 PID。重启后的计划任务读到断电期间留下的无效 JSON 状态并以 `JSONDecodeError` 退出。该事件是主机异常关机，不是训练失败、CUDA OOM 或队列主动中断。

为保持已冻结 attempt 不漂移，原 `scripts/run_dyt_cs_recovery_chain.py` 保持 input manifest 登记的 SHA256 `73c90f21bf2f0186c791052ed3f728bf42506abf2d594b7d1552d921fa950d5f`；增强逻辑另存为 `scripts/run_dyt_cs_recovery_chain_v2.py`，隐藏计划任务只切换运行器入口，不修改训练源码、配置、权重、验证分数或选轮锁。v2 增加有限 JSON 重试与路径化错误、状态写入 flush/fsync、损坏状态归档、存活进程扫描、死亡批次锁归档及 traceback。共享 GPU 锁只有 owner task 与当前批次一致且 PID 已死亡时才自动归档；未知或损坏的共享锁继续停机检查。恢复契约测试15项、截面与金融收益模型测试33项通过。

## 冻结文档漂移

2026-12-02 02:11，在 follow-up 历史评分仍运行时，维护者错误地把上述事件追加到已被 follow-up input manifest 冻结的 `research_20261201_dyt_cs_runtime_recovery.md`。批次在后续完整性复核时按预期以该路径的 SHA 不一致退出，恢复链于02:12停止。此失败不是模型、数据、权重、验证锁或评分损坏；是运行中修改冻结输入造成的人工协议违例。

处理：将原文档恢复到登记字节和哈希；事件记录迁移到本文件。恢复前对 follow-up 全 input manifest 逐项校验，只有全部匹配才重新启动 v2。今后的运行事件不得写入任何在活动 attempt manifest 中登记的文件；一律创建独立、非冻结的追加记录，待批次 complete 后再更新索引与结果页。

最终完成要求 follow-up、industry、soft-industry 三批各自 state、退出码和 `report/complete.json` 一致；在该门满足前，本记录不提前写成 complete。

## 最终验收

2026-12-04 04:21 Asia/Shanghai 前后三批均达到 `state=complete` 且各自 `report/complete.json=complete`；恢复链写入 `status=complete`，隐藏计划任务最终退出码为0并释放全部子进程与锁。follow-up为12训练/12验证/12历史评分，industry与soft-industry各为6/6/6。最终判决分别见[DyT/稀疏/符号结果](research_20261201_dyt_cs_followup_results.md)、[行业分量结果](research_20261201_dyt_cs_industry_results.md)和[软行业池化结果](research_20261201_soft_industry_pool_results.md)。
