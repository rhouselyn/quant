# 可独立运行的 ROOT 单周策略包

2026-12-14，Asia/Shanghai。root-kit-v1，本轮完成。[冻结方案](research_20261214_root_kit_protocol.md) · [机读汇总](evidence/20261214_root_kit/summary.json) · [验收回执](evidence/20261214_root_kit/receipts.json) · [证据清单](evidence/20261214_root_kit/archive.json) · [改进合集](improvement_candidates.md)

**[下载离线包](evidence/20261214_root_portable/ROOT_strategy.zip)** · [三个示例验收及逐文件哈希](evidence/20261214_root_portable/checks.json) · [压缩包摘要](evidence/20261214_root_portable/archive.json)

这套实现替换旧 BCE 方向层和它的权重，实际输出每只股票的目标侧别与权重。沿用原股级编码、代理监督和名单。输入已经包含 B0 20 权重，P6/T2 各 10 只的顺序，三套 50×129 原股票表示，市场情景、趋势、按当周名单回算的两侧 272 日冲击，以及本系统前一期 XJOINT 影子目标。三方向头封存为 42、43、44 的第 100、14、81 步。无需 PyTorch、旧方向权重、旧分数和未来收益。包中含原决策辅助函数，采用白名单剔除旧方向输入。未包含完整行情、选股训练系统、券源或券商接口。不得视为新数据的交易指令。

## 使用

解压到一个空目录，使用 Python 3.10 及以上版本和 NumPy，验证版本 1.26.4。参考包内 README。三个例子分别为 2018-04-06、2021-01-08、2021-06-04。最后一个为历史首次 XVOTE 额外保护，选例不依据收益。

```powershell
python -B root_strategy.py --case first_validation.json --arm ROOT --top 5
python -B root_strategy.py --case first_test.json --arm XJOINT --top 5
python -B root_strategy.py --case extra_vote.json --top 50
```

查看 decision.score、逐成员 heads、按贡献绝对值排序的 tokens、常规保护 facts.floor、风险上限 facts.limit、最终反侧比例 facts.protect 和各账户 targets。给出下次的 next_state。无交易资格时为空仓状态。逐项解释是基于训练均值的分差归因，不是持有收益预测。六种原账户及主费 / 压力费的绩效见[方向](research_20261214_matched_loss_results.md)、[组合](research_20261214_matched_portfolio_corrected_results.md)、[已读七周](research_20261214_candidate_extension_results.md)。XVOTE 已降为机制对照。这里不为重复计算的账户增加候选名额。

## 独立核验

| 已核账户记录 | 非现金记录 | 非零仓位 | 三头最大分差误差 | 贡献还原最大误差 | XVOTE 最大个股权重误差 |
|---|---:|---:|---:|---:|---:|
| 验证 918 | 840 | 16,351 | 2.38×10⁻⁷ | 2.61×10⁻¹⁰ | 7.93×10⁻¹⁰ |
| 历史 1,770 | 1,770 | 34,807 | 2.14×10⁻⁷ | 1.32×10⁻¹⁰ | 2.27×10⁻⁸ |

[验证逐周账](evidence/20261214_root_kit/validation_review.csv) · [历史逐周账](evidence/20261214_root_kit/test_review.csv)。435 个可交易决策全部同向，13 周现金。ROOT、XTAIL、XBUDGET、XJOINT、XTREND 逐股权重与原账完全一致。XVOTE 使用连续分歧比例，双精度分差引入极小权重误差，代回原单精度分差后误差为零。转移状态在首周、第 57 周及最后一周复读参数并重放。原净账不改。

独立空目录逐一核验三个示例的完整输出，并检查限制交易账户和贡献条数的输出。修改一个权重文件的单字节后拒绝运行。在原仓库可用[打包器](../scripts/package_root_strategy.py)校验和导出任意历史封存周，导出时验证对应周所有头、逐股贡献、六个账户和状态。已实测起始现金、2023-02-24 边界、最后 2026-10-09、拒绝覆盖和拒绝期外日期。历史导出依赖本地原始封存快照，三个示例可脱离仓库运行。

```powershell
python -B scripts/package_root_strategy.py --check
python -B scripts/package_root_strategy.py --date 2023-02-24 --out case_20230224.json
```

原始压缩包 856,878 字节。SHA-256 为 `b74056779bdcfaf96c328b42ae27692c7a1ba844ec7b237263e977cb3922c253`。
