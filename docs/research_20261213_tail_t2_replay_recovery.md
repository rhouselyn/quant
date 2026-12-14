# 六周延伸的列轴名修正

2026-12-13 01:53，Asia/Shanghai。上游回传、日历校验、tail_t2_extension_v1/a001 的 preflight、score、plan 均完成。15 份空头权重在四周重叠区间的 40 个位置和入选秩和均完全一致。a001 的 replay 在检查历史多侧目标时退出 1，report 按依赖阻塞。透视表把列轴名设成 arm，参考表的轴名为空，导致表头断言失败。未结算候选账户。冻结文件不修改。

由 python scripts/run_tail_t2_extension.py publish a002 执行。承接 a001_plan，按原哈希读取已成功的锁单和评分，保留四周门与全部数值检查。构建透视表后统一列轴名为空，不改列、行、股票、权重或决策。新预检覆盖各臂的目标构建并检查和原名单一致，之后重放和汇总。上游原始输出、失败日志与状态留档，规则及统计同[原方案](research_20261213_tail_t2_extension_protocol.md)和[回传日历修订](research_20261213_tail_t2_recovery.md)。
