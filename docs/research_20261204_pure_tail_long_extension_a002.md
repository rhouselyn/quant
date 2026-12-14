# 六周纯多延伸恢复原来的股票排序顺序

2026-12-04，Asia/Shanghai。pure-tail-long-extension-v1/a002。a001逐项复现旧日线输入，但新接续档按下单名次排列股票，原模型推理按股票代码排列。归一化浮点求和因此有约1e−8名义差，超过原账1e−12的要求，系统拒绝写新收益。a002恢复原股票代码顺序，保留原浮点精度与核对阈值。只动推理输入顺序，锁定模型、费档、数据和回放规则不变。重登入口 `python -B scripts/run_pure_tail_long_extension.py publish a002`。[原六周协议](research_20261204_pure_tail_long_extension_protocol.md)
