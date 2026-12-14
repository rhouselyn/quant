# P6 attention-sink a003 运行恢复登记

日期：2026-12-02 Asia/Shanghai。当前 attempt：`attention-sink-a003`，替代 a002 的运行器；科学协议完整继承 [原三 seed 对照](research_20261202_attention_sink_protocol.md)。不修改 BASE、候选模型、数据、seed42/43/44、八轮预算、损失、选轮、费率、晋级门或历史边界。

## 已核实的问题

16:36 检查时，a002 CPU bridge 已 done，CUDA preflight 虽在 worker 中显示 running，实际停在 `wait_for_external_gpu`，三项训练均未开始，无训练 checkpoint。外部 `quant-aris-lab` 的 `GPU_STATE.json` 为 `stage=complete`，本卡仅 446 MiB、0% utilization；a002 却只接受 `backbones_finished/resource_cap/needs_attention`，漏认实际完成状态 `complete`。这是运行器状态契约错误。

已归档 a002 当时的 job state、GPU lease 和 gpu_wait 到 `attempts/a002/recovery_20261202_1638/`。核验 PID/创建时间、命令行和无子进程后，只终止该空等 CUDA runner，由原中央 worker 收集非零退出码、释放 lease 并阻塞旧消费者。旧 attempt 源码、manifest 和回执保持原件。

## 唯一执行修订

a003 的 GPU 等待门接受 `complete/completed/done` 及既有终态，仍同时要求显存占用低于 500 MiB、GPU utilization 低于 5%。增加回归测试，覆盖实际 `complete + idle`、运行中、未知状态和设备仍忙。

grouped-FFN 在其它恢复中已从 a001 换到 a002，且其 a002 report 现已 done；新 CUDA job 的资源顺序绑定实际 `grouped_ffn_ap_a002_report`。这是资源顺序身份修正，不消费前序实验结果。

新 attempt 从同一父冻结源重新构建，CPU bridge 重做，之后 CUDA 门、42→43→44 训练/验证、统一历史评分和报告沿原协议执行。原科学假设与停止线不变；历史只在三份新锁全部生成后评分。

## 复现与验收

入口仍为 `scripts/run_attention_sink_experiment.py prepare/publish`，冻结 cwd 为 `outputs/attention_sink_v1/attempts/a003/source`，manifest 显式登记 a002 的路径和 SHA。新作业前缀 `attention_sink_a003_`，全部由现有系统宿主管理的中央 worker 执行。

本次恢复完成的标准是 CPU/CUDA 门通过、seed42 实际开始且日志推进；这不代表三 seed 研究已完成。最终研究完成仍按原协议的完整状态、评分锁、报告、退出码与 lease 释放验收。不得把排队或 running 标志作为完成。
