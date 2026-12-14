# 个股尾损批次a002空候选验收恢复

2026-12-03，Asia/Shanghai。a001两侧均未选中，历史正确生成0行候选目标。中央worker验收器要求声明的Parquet至少有一行，把这份636字节空表列为missing，命令本身退出0。a002按原协议重新执行，固定空表的列，另写包含候选侧、行数和Parquet SHA的JSON。无晋级时须为零行，有晋级时须有实际逐股记录；声明该收据为必需产物。验证指标还须与a001字节相同。a001源码、锁、周账和失败状态封存。研究门、公式、候选及费用保持原登记。[失败记录](../outputs/research_worker_v1/queue/state/constituent_tail_a001_history.json) · [原协议](research_20261203_constituent_tail_protocol.md)
