# B0纯多延伸统一归档决策日键

2026-12-04，Asia/Shanghai。a002接续[原预登记](research_20261204_b0_weight_extension_protocol.md)。a001预检通过，42号成功完成模型推理后，逐点分数桥因历史决策日是字符串而新产物为时间戳，按键连接报错。队列记录42号退出码1，其余评分与回放因依赖阻塞。无晋级锁或比较收益产生。

两套日期都显式转换为时间戳，要求四周、全部580股及锁定轮次构成的完整索引逐键相同，然后再核对分数。沿用原输入、模型、权重、验证范围、收益口径与精度。旧批次及日志保留。执行 `python -B scripts/run_b0_weight_extension.py publish`，新产物在 `outputs/b0_weight_extension_v1/a002`。
