# ROOT 券量受限版在空目录与原周账对齐

2026-12-14，Asia/Shanghai。reserve-kit-v1，本轮完成。[冻结方案](research_20261214_reserve_kit_protocol.md) · [机读汇总](evidence/20261214_reserve_kit/summary.json) · [验收回执](evidence/20261214_reserve_kit/receipts.json) · [证据清单](evidence/20261214_reserve_kit/archive.json) · [改进合集](improvement_candidates.md)

## 可直接复算的程序

[下载 ROOT_offline.zip](evidence/20261214_reserve_portable/ROOT_offline.zip) · [文件哈希与测试](evidence/20261214_reserve_portable/checks.json) · [完整性清单](evidence/20261214_reserve_portable/archive.json)。解压后在只装有 Python 和 NumPy 的目录中运行。启动脚本是 [root_offline.py](../scripts/root_offline.py)。以下两条命令比较 2019-03-15 主空且有保护时，空头全都借不到的两种处理。

```powershell
python -B root_offline.py --case protected_short.json --arm SPLIT --percent 0 --mode basic
python -B root_offline.py --case protected_short.json --arm SPLIT --percent 0 --mode reserve
```

basic 只缩空单，原有多头保护会变为净多。reserve 在主空时随可借量缩放两侧，零供给时现金；主多时按借不到的空额减持多头，名义净仓保持不变。可借比例可选 0、25、50、75、100，统一作用在所有空单。PULSE 对应双窗 XBOTH，另有 SPLIT、DEPTH、UNION、JACK。实际成交还可能受交易状态或临时召回影响。

## 证据和边界

a001 六个阶段。使用已准备的当周股票表示、原始两侧名单、趋势与日冲击、独立 ROOT 参数。无需旧 BCE 的参数、分差、选边或交易收益，无需网络。股票编码器、选股和行情制作在包外，未连接实际交易接口。这些情景共用市场日期，不增加独立样本数量。已有判断以各自的压力试验为准。本次不新增收益证据。

- 验证 153 周与连续 302 周共 455 个决策日期，最后为 2026-11-27，不含后续目标。5 个策略 × 2 种处理 × 5 档额度 × 2 费 × 2 个独立起账段，共 200 条净值账。连续账还截前 295 周，核对 300 组指标。45,500 个账户费率周、435,320 条非零逐股目标全部复现。最大目标差不超过 4.86×10⁻¹⁷，周账差不超过 6.67×10⁻¹⁶，指标差不超过 2.85×10⁻¹⁴。每周按真实漂移和借券天数，缺估另算不利 20%。
- 样例包含 2018-01-05 现金、2018-04-06 首个有效验证、2021-01-08 首个历史、2019-03-15 首个 SPLIT 主空有保护和 2018-08-24 首个 JACK 额外保护。空目录试跑的 16 条符合预期，非法比例、模式、额外字段和改动模型均拒绝。重复打包校验 SHA-256 为 `1ac7ed76215c1dda65543c3f1cfd4d41a3e19e28253246e2b7906d655c0c2372`。
- [验证核算](evidence/20261214_reserve_kit/validation_verified.csv) · [连续核算](evidence/20261214_reserve_kit/continuous_verified.csv) · [打包脚本](../scripts/package_root_offline.py) · [三项同额供给试验之一](research_20261214_plain_supply_results.md) · [逐只可借限制](research_20261214_name_supply_results.md)。
