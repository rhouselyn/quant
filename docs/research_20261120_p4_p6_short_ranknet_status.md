# P4、P6 空侧跨界 RankNet 入队记录

2026-11-21 03:08:24，北京时间，本批自动接续两批前序并完整验收。P4、P6 各四个新种子、八轮、历史评分和三组策略回放均完成。[完成时间线、收益、回撤与删周结果](research_20261120_p4_p6_short_ranknet_results.md)。

## 2026-11-20 入队快照

2026-11-20，Asia/Shanghai。状态等待前序。[冻结协议](research_20261120_p4_p6_short_ranknet_protocol.md)。09:26:40 启动本机监督进程 PID 25040。09:28 状态已核对，P6 优化器批次持有共享 GPU 锁，原 P6 seed45 在训练，P 系列线性精排监督在等 P6 完成。本批明确依次等待这两条前序的完整报告，再按共享锁进入训练。当前新主干完成 0/8，历史回放尚未开始。

原 P4 四个种子的拟合、验证锁、分数及模型文件已通过原校验器。新 P4、P6 八份配置与各 seed 父配置逐项相同，增加的配置项仅为 RankNet 辅助输入和模式。P6 四个原版的评分和锁会在前序完成后再次核对，P4 和 P6 已有模型不重复训练。CPU 合成前后向显示两家族保留零初始化均值头下的首个原损失步骤，随后辅助梯度校准至 25%。用已锁的 P4 和 P6 原分数核对原单位融合与硬名单；复用已知账本检验两家族删周报告，得到 384 条指标与 96 条配对指标。实际新候选收益以未来产物为准。

入口 `python -u scripts/run_p4_p6_short_ranknet.py --run`，当前状态和日志在 `outputs/p4_p6_short_ranknet_v1/`，配方、快照与冻结源码绑定于 `input_manifest.json`。依赖验收通过后串行运行八个八轮训练，八份新验证锁全部齐备后评分历史。然后自动写 `performance.csv`、`paired.csv`、`yearly.csv`、`excluded_dates.csv` 和结果页 `docs/research_20261120_p4_p6_short_ranknet_results.md`。
