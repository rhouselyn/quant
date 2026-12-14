# 换手投影的资金精度修订

2026-12-04，Asia/Shanghai。pure-backbone-execution-v1/a002 接续 a001。a001 的样例最优性检查通过，实账的纯多 LIGHT 完成后，下一组 NEAR 的总名义在约1e−12尺度越过回放上限，验证中止，未生成选择锁。收紧二分精度至54次、资金总量绝对误差收紧至2e−13，并加入实际20股量级的接续例。其余目标、候选、阈值、原模型权重、交易日与选择标准均沿原协议。旧日志与检查点留档。重新登记入口 `python -B scripts/run_pure_backbone_execution.py publish a002`。[原协议](research_20261204_pure_backbone_execution_protocol.md)
