# 双亏空仓状态头：日期类型核验修复 a002

2026-12-04，Asia/Shanghai。父[冻结协议](research_20261204_payoff_gate_protocol.md)，记录ID payoff-gate-v1，a002 supersedes a001。用户已授权本轮登记、启动和按最新混合baseline验收，修复不改变研究范围。

a001 preflight 已done/退出0：混合153周双费七字段账本误差0，CPU B0 seed42两折分数最大误差4.62e-7、7.15e-7，140周旧方向输入/信号桥接和恢复自检通过。随后四个需要重导出的种子在首个四日块核验时，`np.testing.assert_array_equal(list(Timestamp), DatetimeIndex)` 将object与datetime64数组判为不等，虽然显示日期相同。首个标量块已原子保存，但未提交完整导出收据；下游不会读取失败生产者。

修复为显式DatetimeIndex日历核验，同时拒绝重复股票日键和非有限分数；新增对象日期/错误日期/非有限分数回归测试。旧attempt源码、日志、状态、失败块不覆盖。a002从原权重重新恢复分数，不读取a001未验收块；保留原标签、0.60阈值、三头初始化、预算、选轮、费用和混合对照，新增attempt依赖图与输出命名。a002冻结目录同时保存本修订和父协议，入口 `python scripts/run_payoff_gate.py publish a002`，产物 `outputs/payoff_gate_v1/a002`。原GPU任务保持运行。

分项完成与接续仍按真实中央state、进程、日志和产物交叉核验；a001失败不构成预测假设被否定，也没有读取候选历史收益。
