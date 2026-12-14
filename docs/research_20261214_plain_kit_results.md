# ROOT 简化保护的单文件策略包

2026-12-14，Asia/Shanghai。plain-kit-v1，本轮完成。[冻结方案](research_20261214_plain_kit_protocol.md) · [机读汇总](evidence/20261214_plain_kit/summary.json) · [验收回执](evidence/20261214_plain_kit/receipts.json) · [证据清单](evidence/20261214_plain_kit/archive.json) · [改进合集](improvement_candidates.md)

[下载 ROOT 简化策略](evidence/20261214_plain_portable/ROOT_slim.zip) · [示例及哈希](evidence/20261214_plain_portable/checks.json) · [压缩包清单](evidence/20261214_plain_portable/archive.json) · [单文件实现](../scripts/root_slim.py) · [决策和净账复核](../scripts/run_plain_kit.py)

现在可以用一个脚本、三份 ROOT 权重、NumPy 及当周投前输入计算 PULSE、DEPTH、UNION、SPLIT。没有其他模型文件依赖。仅含方向与组合层，原上游的 128 维股票表示、B0 尾损名单与 P6/T2 排序、趋势和两个实际篮子的 272 日历史损失仍要按相同规则提供。目标与真实成交之间的可借性、冲击、费用和合规条件须另核。脚本无网络、交易接口和实盘变更。不会为旧账增加第二份市场证据。

## 从示例开始

在解压目录内运行以下命令。只需 Python 3.10 及以上与 NumPy，核对版本 1.26.4。

```powershell
python -B root_slim.py --case both_risks.json --arm SPLIT --top 5
python -B root_slim.py --case one_risk.json --arm UNION --top 10
python -B root_slim.py --case first_test.json --top 50
```

[2018-04-06 验证首周](evidence/20261214_plain_kit/first_validation.json) · [2021-01-08 历史首周](evidence/20261214_plain_kit/first_test.json) · [2021-06-04 两种风险](evidence/20261214_plain_kit/both_risks.json) · [2021-06-18 仅一种风险](evidence/20261214_plain_kit/one_risk.json)。后两者是历史第一次出现相应数量的保护。先按日期选择、未看收益。四例均在空目录完整复算，参数被改一个字节以及输入含前期账户字段时会拒绝运行。

1. 先看 decision.heads 和 decision.score。每侧取输入均值，经过对应的投影、归一化和残差读出，两个侧别分数加截距得到单头分差，三成员再等权取均。正数主多，其他主空。先取均值可以减少逐股计算，等价性依赖投影是仿射且之后按侧别取均值。三份检查点为 42、43、44 的第 100、14、81 步。
2. decision.omit 逐次删除一个方向输入后重新求均值，difference 为完整分差减去删除后分差。flip 说明该次删除会改变方向，flips 是这类删除的次数。删股只改模型输入，不改真实交易名单。不能把各次差值相加作为总贡献，或把次数解释为概率。[参考项可加分解](research_20261214_root_kit_results.md)另有封存。
3. facts.opposed 表示原慢趋势计入压力券费后是否反对主方向，five 和 twenty 是两种下行冲击和预算，loss 与 budget 为从峰值至当前的未收复比例和预算。protect 为最终反侧比例。两种风险都出现的示例中，双窗给 9.56%，未收复跌幅给 25%，SPLIT 取均值 17.28%，UNION 取 25%。targets 按证券、侧别与正权重输出。去掉 --arm 同时列出四个账户，--top 只限制敏感性显示。
4. 不接受旧方向、未来盈亏、上周影子账户和快情景估计。输入仍依赖训练股级网络、代理标签、原始样本和初始参数。保留[历史同窗结果](research_20261214_plain_guard_results.md)和[连续 302 周的降级判断](research_20261214_plain_extension_results.md)。

## 复核记录

| 窗口 | 有效方向 | 主空周 | 账户周 | 非零目标 | 任一次删股可翻向 | 翻向次数 / 删除数 |
|---|---:|---:|---:|---:|---:|---:|
| 验证 153 周 | 140 | 21 | 612 | 10,887 | 8 | 55 / 7,000 |
| 历史 295 周 | 295 | 70 | 1,180 | 24,479 | 41 | 375 / 14,750 |

[验证逐周](evidence/20261214_plain_kit/validation_panel.csv) · [历史逐周](evidence/20261214_plain_kit/test_panel.csv)。全体 435 个有效方向同向，13 次现金处理相同。与先投影再平均的双精度脚本对账误差低于 9×10⁻¹⁶。三头对原单精度分差误差低于 2.38×10⁻⁷。实际移除每个输入重新计算与批量等价式的分差逐次相同。采用直接连乘和分位插值复算保护，最大风险量误差低于 7.22×10⁻¹⁶，非零股票权重误差低于 2.78×10⁻¹⁷。独立逐股成交和漂移、交易及券费、缺估不利 20% 的周账最大误差低于 1.34×10⁻¹⁵。原每日路径周末净值误差低于 2.14×10⁻¹⁴，联合回撤均已对回。

用[打包器](../scripts/package_root_slim.py)在原项目复核或导出封存周。实测起始现金、2023-02-24 方向边界和最后日期，重复路径与期外日期拒绝写入。单周导出依赖本地冻结文件，包内示例不依赖原项目。

```powershell
python -B scripts/package_root_slim.py --check
python -B scripts/package_root_slim.py --date 2023-02-24 --out example_20230224.json
```

体积 1,035,616 字节。原压缩包 SHA-256 `f8b933bda74feb9488a8d5fdf22ccb51535b1dfb54f0abd264600dd301743bcc`。
