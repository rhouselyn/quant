# 单侧强模型融合 a003 恢复

2026-12-03，Asia/Shanghai。a002已完整复现46号纯多周账；44号纯空的原件复现断言在首个有券源周失败，未生成验证指标及选择锁。原DyT评分文件把日期保存为字符串，而执行面板使用时间戳。原DyT报告在融合前显式转换日期。a003恢复这一步并增加每个决策周必须有匹配有效分数的断言。保留逐周七字段复现门，不改变资格、排名、组合或选择规则。复现命令 `python scripts/run_side_specialist_blends.py publish a003`。[a002编码修复](research_20261203_side_specialist_blends_recovery.md)
