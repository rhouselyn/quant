# 保守对冲执行修正

2026-12-13，Asia/Shanghai。net-hedge-v1/a001 共用的作业入口启动时需要 fit 处理器，已冻结规则没有训练阶段的函数，在预检前退出。没有新订单、训练或收益。[旧失败与六项阻塞](evidence/20261213_net_hedge_recovery/a001.json)，SHA-256 为 `6f2a6a48acd5d1d06373026f65508fed151883750f28e75c3f17b627a0364cd2`。

a002 在现有步骤校验旧情景估值来源，记录参数文件和两期信号哈希、固定费用、二次系数及网格至 fit.json，从而将[原协议](research_20261213_net_hedge_protocol.md)的冻结父模型及常数纳入下单锁。不调用训练，不改任何估值、时段、门槛、计算、阶段、选模或验收。复用原外部依赖，从预检重跑。命令 python -B scripts/run_net_hedge.py publish a002。
