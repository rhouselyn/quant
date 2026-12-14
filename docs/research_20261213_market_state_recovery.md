# 全截面状态预检的类型修正

2026-12-13，Asia/Shanghai。market-state-v1 的 a001 预检在判断输入是否有限时报 TypeError，[退出与六项阻塞](evidence/20261213_market_state_recovery/a001.json)。没有写出 ready、训练拟合、验证订单或收益。旧尝试保持不动。

ret1>0 的布尔列在排除没有 ret1 的股票后成为对象列，按日均值保持 object，NumPy 有限性检查无法执行。对 BQ_F0_r2 截至 2017 年 320,718 个可见股周、907 个日期重算。布尔判断先转 float64 再屏蔽，均值与原计算逐点差为零，且与上涨数除有效收益数逐点一致。首个无有效收益的日期仍为缺失。a002 不改[原登记](research_20261213_market_state_protocol.md)的输入、门槛、数据、队列阶段、对照或选择顺序。预检先独立复核分子、分母。按原外部依赖全新尝试，命令 python -B scripts/run_market_state.py publish a002；原记录 SHA-256 为 `0fb5436be5793cbdc989ea945c921db6e9bfc146a946b9c3bc1ad0df2dbd7265`。
