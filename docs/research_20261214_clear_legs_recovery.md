# 日线可加对照的风险输入类型恢复

2026-12-14，Asia/Shanghai。clear-legs-v1。[原方案](research_20261214_clear_legs_protocol.md) · [原阶段与失败回执](evidence/20261214_clear_legs_recovery/a001.json)

初检通过，首个验证目标尚未封存，未生成本臂收益。使用数据表中单格读出的 numpy.float64 传入只接受内建数字的旧检查器，触发 ValueError。后继四阶段阻塞。[原回执](evidence/20261214_clear_legs_recovery/a001.json) SHA-256 为 `1cd0f5ee70124a205562bf7565f89fc1df9d2dc4bc07b781d6ad7a51c28a83f8`。

在单次保护接口的调用点以 float 显式转换同一数值，保持输入精度与校验器不变。新 attempt 清空起算，重做所有阶段，原模型、窗口、阈值和结算口径不变，不覆盖原目录。命令 `python -B scripts/run_clear_legs.py publish a002`。这条线是用户强调训练集合后需收尾的旧批，不能视作已摆脱代理监督。
