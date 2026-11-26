# 股票、指数价量与期权曲面三臂：准备及入队交接

2026-11-19，Asia/Shanghai。[冻结协议](research_20261119_stock_option_joint_protocol.md)。2025 和 2026 均为已读历史。

## 数据验收

共同 B0 训练锚点 96 周（2023-01-06 至 2024-11-22），验证 51 周（2025-01-03 至 2025-12-19），历史复检 42 周（2026-01-02 至 2026-10-23）。训练比三品种 Ridge 使用的 100 周少四周，其任务相对本批的五周 B0 辅助隔离口径不同。验证与复检按股票计划开盘日历及原快照截止取共同周。对应机器记录见[日期](../outputs/stock_option_joint_v1/dates.json)与[冻结清单](../outputs/stock_option_joint_v1/manifest.json)。

| 三项期权特征齐备周 | 训练 | 验证 | 复检 |
| --- | ---: | ---: | ---: |
| IO | 85 | 47 | 36 |
| HO | 65 | 39 | 35 |
| MO | 82 | 47 | 36 |

每品种指数输入在三个区间各为全覆盖。曲面覆盖不足的周保留，可用的连续特征正常输入，其余用训练期中心值与完整性标记表达。各列覆盖见[覆盖记录](../outputs/stock_option_joint_v1/coverage.json)。

## 状态与恢复

2026-11-20 01:50:43（上海）完成。九个主干各提交八轮，出具 1,674 条周账。固定第八轮，SIO 相对 SI 三 seed 等权的周净收益差，2025 验证为 +14.60/+12.44 bp（10/30 bp 两费档，区间均跨零），2026 已读复检为 −24.69/−29.79 bp。2026 两费档三个 seed 均降低，期权特征未呈现跨期稳定增量。最终产物散列复核通过，`complete.json` SHA-256 为 `30ce929a206732caecdfb5f206e906586fbdb85e851ef6a2b4e4e596c16df4f1`。[两档指标](../outputs/stock_option_joint_v1/report/metrics.csv) · [配对区间](../outputs/stock_option_joint_v1/report/paired.csv) · [最终验收](../outputs/stock_option_joint_v1/report/complete.json)

2026-11-19 18:17（上海）已入队。三臂各用完整 580 股模型完成一个 CPU 批次和验证前向，同 seed 初始张量摘要相同，真实数据的两周开盘代理回放通过。GPU 后台进程 PID 51696，首次状态为 `waiting_dependencies`。P4/Muon 已完成，等待空侧 RankNet、锚点精排和主干 2×2。新批当时未持有 GPU 锁。共 9 次训练、72 轮，尚无新收益结论。[CPU 验收](../outputs/stock_option_joint_v1/cpu_selfcheck.json)

2026-11-20 01:34（上海）复核。首次后台进程于 11-19 23:40 在 2 GiB 空间检查处退出，未生成 GPU run。空间恢复后由 PID 35128 重启原冻结任务并取得共享 GPU 锁。纯股票 seed42 已提交八轮，指数价量 seed42 正在训练。期权空腿已登记为等待本批完成的后续任务。[首次状态](../outputs/stock_option_joint_v1/state.first_attempt.json) · [重启日志](../outputs/stock_option_joint_v1/supervisor.retry1.log) · [空腿协议](research_20261120_option_put_rotation_protocol.md)

入口在仓库根设置 `PYTHONPATH=src` 后运行 `python -u scripts/run_stock_option_joint.py prepare`、`check`、`run`。`run` 读取冻结源码与清单，遵循既有共享 GPU 锁。实际状态见[状态](../outputs/stock_option_joint_v1/state.json)、[后台日志](../outputs/stock_option_joint_v1/supervisor.log)与[最终验收](../outputs/stock_option_joint_v1/report/complete.json)。
