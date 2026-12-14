# 580 股与国证 A 指日线更新至 12 月 11 日

2026-12-13，Asia/Shanghai。q1-december-v1，本轮完成。[冻结方案](research_20261213_q1_december_protocol.md) · [数据核验](evidence/20261213_q1_december/summary.json) · [验收回执](evidence/20261213_q1_december/receipts.json) · [证据清单](evidence/20261213_q1_december/archive.json) · [改进合集](improvement_candidates.md)

## 验收结论

- 原样本 580 股，各取得一份原始日线与后复权日线，[1,160 个文件指纹](evidence/20261213_q1_december/acquisition.json)。两路各核对 2026-11-16 至 11-30 的 6,379 条重叠日线，未发现重述或日期差异。[追加](evidence/20261213_q1_december/overlap.json)各 5,219 行共九个交易日，12-03 各只有 579 条，保留缺口，其余每日 580 条。没有覆盖 11-30 及以前的数据。399317 共 5,307 条，与原指数 5,262 条重合且一致。
- 标准 Q1 构建结果 1,406 周、580 只股票。原 1,404 周 814,320 个股周和市场周特征、573,613 条原已成熟有效标签通过检查。11-27 有 580 个有效监督时钟，11-30 开盘到 12-07 开盘。12-04、12-11 有效数均为零，保持右删失。这里只做数据时钟和一致性验收。没有查看新周收益、排名或方向。[后续冻结账户](research_20261213_december_book_protocol.md)必须先封存意向再结算。
- 固定股票池、回溯复权、可借代理不代表真实历史可得。新增可结算周只有一周，不能把累计历史当新增独立证据。没有设置周期刷新。

## 复现

[快照登记](evidence/20261213_q1_december/snapshot_manifest.json) · [执行脚本](../scripts/run_q1_december.py) · [独立检查](../scripts/verify_december_data.py)。队列六项均正常退出。python -B scripts/verify_december_data.py a001 在验收新增周时只取日期、代码、有效性和时钟列，重验原件及产物。快照 ID 为 `32ad1c221b095bf4aa8a203efb91084e5df89b6e65efcefe89cf364391b6aac8`。outputs/q1_december_v1/a001 的 manifest 摘要为 `4aae6f657b828baf17d2855f374b28aa4e29f82bbac8dba8da6c957f5dfc7b08`。原件和全快照只保存在本机。
