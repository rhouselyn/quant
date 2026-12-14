# 十四个连续研究账户的两次目标封存

2026-12-14，Asia/Shanghai。december-lock-v1，本轮完成。[冻结方案](research_20261214_december_lock_protocol.md) · [机读汇总](evidence/20261214_december_lock/summary.json) · [验收回执](evidence/20261214_december_lock/receipts.json) · [证据清单](evidence/20261214_december_lock/archive.json) · [改进合集](improvement_candidates.md)

## 封存范围

两份均在 2026-12-14 09:30 开盘和项目 18:00 标签可见时刻以前生成。12 月 4 日的入场已发生，不作为决策当时的事前样本。12 月 11 日只存目标。**本批没有给这两个决策周计入任何收益。**

| 次序 | 上海时间 | 账户 | 摘要 SHA256 |
|---|---|---:|---|
| [a001](evidence/20261214_december_lock_original/summary.json) | 05:36:35 | 9 | b148f3345ebcf691e159a4d02581eefa3e0689750487aba04e2f3f9802ab4dcc |
| [a002](evidence/20261214_december_lock/summary.json) | 06:10:31 | 14 | 448a9c8fcb5b8bde0dc567881118c2f7e4047ddaa75b34e204c9fdac40b4a9ba |

- [原九项](evidence/20261214_december_lock_original/archive.json)为 BASE、TAIL、T2、TAIL_T2、QUORUM、BUDGET、JOINT、TREND、SCALED。新锁对前 295、302、303 和 304 周的九项共 36 份逐股目标摘要逐一相等。与已验收的账户、对冲和价格截短复算的目标最大误差为零。
- [独立替换](research_20261214_matched_loss_results.md)只有 ROOT 通过全部替换门。[组合控制](research_20261214_matched_portfolio_results.md)加入 XTAIL、XBUDGET、XJOINT、XVOTE。XTREND 两期过门类型不同，未按此批延伸。新头在 10-09 交界处每套输入名单一致、分数最大误差 1.05×10⁻⁷ 以内，历史 295 周目标无偏差；去掉旧方向字段后仍相同。两周未结算名单和逐股权重只留冻结目录。两次各为三阶段。
- 下一步先复算至 11-27 的[连续 302 周](research_20261214_candidate_extension_protocol.md)，再按[价格成熟门](research_20261214_q1_close_protocol.md)核实唯一新周和[延续账户](research_20261214_close_ledger_protocol.md)。禁止用新收益挑选账户。封存不改变原判决、不接入交易。
