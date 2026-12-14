# PLAIN6 目标在退出开盘后单独封存

2026-12-14，Asia/Shanghai。lite-lock-v1，本轮完成。[冻结方案](research_20261214_lite_lock_protocol.md) · [机读汇总](evidence/20261214_lite_lock/summary.json) · [验收回执](evidence/20261214_lite_lock/receipts.json) · [证据清单](evidence/20261214_lite_lock/archive.json) · [改进合集](improvement_candidates.md)

## 锁定边界

封存于 2026-12-14T10:39:07.964868+08:00。**12 月 4 日那周的 12 月 14 日退出开盘已经发生。** 本次研究未读当日行情，早于 18 时标签时钟，但属于事后补锁。未加入此前的开盘前研究名单。原 302 周与 303 周的独立接续由三窗判决决定，补充观测不改变名单。12 月 11 日只封存目标，不得打开未结算仓位和收益。

只使用 B0 尾损权重、P6 等权、ROOT 向量与慢趋势。重新从冻结行情取截至当周的日冲击，后九周按日期逆序、每次截断重算，目标完全一致。前 295 周逐笔与原 PLAIN6 目标核对，证券和侧别完整一致，最大权重误差 6.94×10⁻¹⁸。304 周均使用一倍总名义资本，日期和证券侧别不得重复。本批不计价，不改原策略。

| 决策周数 | 目标前缀 SHA-256 |
|---|---|
| 295 | `8c1b81908d8bb46dfccbe3bef34f39b1111048fd8dfa45a7af4d54fcedd1ebc6` |
| 302 | `c80a92309591a2f080c0fe9d27552830f5235111b366c2ac91501d9278be0ee2` |
| 303 | `738a9209303fe40249a4b0d8c69d7d0cd9d8394065e74db9d325a1c7afbe2bc6` |
| 304 | `0e96893afbfda8ed1e8faf34d3ed06c684f2147f8016792e8fdef3073318c252` |

[锁摘要](evidence/20261214_lite_lock/locked.json) · [冻结实现](../scripts/run_lite_lock.py) · [302 周复核](research_20261214_lite_extension_protocol.md) · [303 周事后补账](research_20261214_lite_close_protocol.md)。a001 三项阶段收据已核。
