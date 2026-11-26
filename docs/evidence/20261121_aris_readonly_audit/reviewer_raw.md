# 只读审查原始报告

审查对象：`C:/Users/14815/Projects/quant/outputs/ensemble_frozen_bce_v1`。  
审查日期：2026-11-21，Asia/Shanghai。  
`review_model: unknown`；`review_independence: same-family`；`acceptance_status: provisional`。

**总体判定：WARN。数值核验 PASS；新增确认问题是来源指纹记录不一致及依赖覆盖不足，未确认收益或指标数值错误。** 新上下文审查不构成跨模型独立验收。

本审查读取了项目入口、技能、研究经验、归档规则、本次审计协议、原协议与结果，以及下面列出的真实数据和源码。只做读取、哈希和 CPU 内存计算；没有写文件、启动训练、执行管线 `main`、读取凭据或访问外部账号。Python 均以 `python -B -` 执行，相关线程环境上限为 2。

## 一、已确认的新问题

### F1：原审计的公式帮助器指纹无法与现存原件对应——WARN

**直接证据：**

- `outputs/ensemble_frozen_bce_v1/audit_20261120.json:37`：

  ```text
  formula_helper_sha256:
  30cdf67451572c842788a449250eae65ae96202d3019e5634984732fce18c5dc
  ```

- 原批实际从 `report_rolling_anchor_seeds` 导入 `checked_stats, paired`，见 `scripts/replay_ensemble_frozen_bce.py:9`。
- 当前 `scripts/report_rolling_anchor_seeds.py` 的 SHA256：

  ```text
  900cb4832c1429d5b6810efa237680b830c9005f04e9d223bd21ead5031f47da
  ```

- 更早的以下结果记录也列出当前 `900cb483…`：

  - `docs/research_20261118_rolling_anchor_seeds_results.md:497`
  - `docs/research_20261119_linear_seed_ensemble_results.md:211`
  - `docs/research_20261119_rank_blend_results.md:113`
  - `docs/research_20261119_rank_ensemble_results.md:227`

- 对当前文件分别计算原始字节、LF 与 CRLF 哈希，均未得到 `30cdf674…`，因此不能仅以常见换行格式解释。

**重要限定：**这确认了**审计记录与现存帮助器原件的指纹不一致**，不能确认“审计后源码被改动”。没有取得 `30cdf674…` 对应历史原件，无法判定是记录错指对象、当时版本不同，还是其它原因；也无法比较其实际调用函数是否改变。

**依赖覆盖方面：**`scripts/replay_ensemble_frozen_bce.py:58–60` 构造的 28 项输入清单绑定了主脚本、协议、信号、执行标记、借券资格、排名和父周账本，但没有绑定下列真实执行依赖：

- `scripts/complementary_books_data.py`
- `scripts/evaluate_dataset_three_year.py`
- `scripts/eval_weekly_architecture.py`
- `scripts/report_rolling_anchor_seeds.py`
- 下游实际指标和配对实现文件。

其中 `evaluation_frame` 还会读取历史快照 manifest、labels、sessions、weekly；本批输入 manifest 也未直接纳入这些文件。旧审计另记了历史快照 manifest 哈希并检查父绑定，能补一部分数据链，但不能完整补足上述源码历史身份。

**与旧审计/经验的关系：**原 `audit_20261120.json` 已披露“不独立逐股完整回放”，但未披露此指纹矛盾；本项是相对该旧审计新增确认的来源记录问题，而非把既有执行代理限制改称新错误。

**结论影响：**不能仅凭旧审计的帮助器哈希，声称本批完整历史执行环境已冻结并可逐文件复现。以下独立复算仍通过，故没有证据据此否定已有数值结果。

**建议：**在新审计记录保留两组哈希及未知原因；若以后能取得历史帮助器原件，再比较实际调用函数。未来批次按真实执行闭包登记源码及快照身份。本次不修复、不重写旧记录。

## 二、确定性核验结果

| 检查 | 实际覆盖与结果 |
|---|---|
| 完成标记 | `complete.json.status=complete`；四个输出存在，行数匹配 |
| 原输入哈希 | `input_manifest.json.files` 的 28 项全部匹配 |
| 原输出哈希 | `complete.json.files` 的 4 项全部匹配 |
| 原报告及旧审计哈希 | `complete.json.results_sha256`、`audit_sha256` 均匹配 |
| 历史快照 | manifest SHA=`11c9622d5219aa5401924601162f55ba92d811d6e5e44108a34cb37e11968f5b`，匹配旧审计；labels、sessions、weekly 均匹配该 manifest |
| 周账本结构 | 8,260 行；7 臂×2 模式×2 费用×295 周；策略/日期键重复数为 0 |
| 日期 | 2021-01-08 至 2026-10-09；295 周；相邻退出/下一入场不连续数为 0 |
| 冻结信号 | 225 多周、70 空周；全空信号出现多头实际仓位数为 0；全多信号出现空头实际仓位数为 0 |
| 净收益分解 | `net=gross_ret-trading_cost-borrow_cost` 最大误差 `2.65e-17` |
| 交易成本 | `trading_cost=turnover*trade_bps/10000` 最大误差 0 |
| 借券成本 | `borrow_cost=short_w*borrow_annual*实际持有天数/365` 最大误差 `4.34e-19` |
| 父端点复现 | 7 臂×2 费档，共14个 fixed50 端点，每臂590行；net/gross/turnover/trading/borrow 最大误差均为 0 |
| 全期与年度指标 | 28 全期＋168 年度的 cumulative、CAGR、MDD、Sharpe、mean_turnover 全部独立复算；最大绝对误差 `4.44e-16` |
| 配对统计 | 全28行的 mean/tail10 点估计和95%区间均独立重算；最大绝对误差 `1.71e-13 bp` |

独立指标复算使用：

```text
levels = [1, cumprod(1+net)]
CAGR = expm1(sum(log1p(net))*365.2425/实际首入场末退出天数)
MDD = max(1-levels/cummax(levels))
Sharpe = mean(net)/std(net, ddof=1)*sqrt(52)
mean_turnover = mean(turnover)
```

独立配对复算没有导入原管线：`default_rng(42)`，5000 次，抽取 `ceil(295/8)` 个相邻8周块，拼接截为295周；两策略复用相同索引。tail10 为各自最差 `ceil(0.1*295)=30` 周的均值之差，区间取重抽样差值的2.5%与97.5%分位数。其实际源码见 `scripts/replay_kit_risk.py:38–40,52–65`，seed见 `scripts/r1111_common.py:21`。

## 三、价格、标签与日历来源——本次覆盖内 PASS

收益来源不是 `raw_open.parquet` 的原始价收益：该文件在实际评价调用中主要提供开盘买卖可执行标记。`scripts/evaluate_dataset_three_year.py:76–154` 从冻结历史快照读取标签，取 `expm1(ret)` 作为多空资产收益；原始标记决定 entry/exit 代理。

标签构造见 `scripts/build_dataset_snapshot.py:82–99`：按实际会话 entry/exit 的调整开盘价计算 `log(exit/entry)`，退出日18:00作为保守可用时点。历史快照 manifest 明确列出 HFQ、raw、交易日历和固定股票池来源。

本次从2021–2026有效标签中等距抽30条，覆盖30只股票，直接读取：

```text
data/akshare_580_daily/daily_hfq/daily.parquet
```

按标签实际 entry_at/exit_at 的开盘价复算 `log(exit_open/entry_open)`，30条最大误差 **0**。

在指定日期范围读取174,580条标签，其中170,780条 valid。有效标签出现 `label_available_at < exit_at` 或 `label_available_at >= manifest.end_exclusive` 的数量为 **0**。此处原 sessions 含节假日无效锚；实际 `phase_proxy` 按决策、入场、退出和成熟时点构造可评价会话，没有使用 `valid.any()` 选择推理日期。共同295周再由 `complementary_books_data.py:112–120` 固定末日并检查持有区间连续。

30条价格抽查与有效标签边界核验不等于完整供应商 PIT 或全部原始行情真实性验收。

## 四、选择、seed、资本与源码调用——部分 PASS，深层继承项未重验

实际主脚本 `scripts/replay_ensemble_frozen_bce.py:61–74` 使用同一个 `fixed_5.gt(0)` 信号映射为0/1多头预算，没有本批新阈值搜索；fixed50使用0.5预算。全多选L20、全空选S10，见该脚本 `:68–72`。S10不排除未持有的虚构多头；LS50沿用父端点。

交易引擎 `scripts/eval_weekly_architecture.py:175–242`：

- 每条策略重新连续回放持仓和交易成本；
- 单股权重分母保持 long20/short10，缺额留现金；
- 毛多空预算不超过1；
- 以周净资本更新下一周持仓权重；
- 费用、借券按实际持有天数计入。

这与协议登记的统一资本分母一致；不存在本批将排名标准化直接当收益或把不同名单现成收益按方向拼接的证据。

已读取P4/P6的五seed选择锁清单及父报告完成标记。P4协议明确seed42–46、八轮、2018–2020完整153成熟周验证、分腿净Sharpe选单轮再邻近三轮、先锁后测试；本批没有训练入口调用。

**未核验：**没有在本次有限审查逐一复算全部父模型梯度、预处理拟合、选轮搜索、五seed完整排名生成、BCE头训练/前向，或逐个验证全部父权重。不能把父批登记或旧审计中的通过写成本次独立重验通过。

## 五、报告数字、范围与措辞——PASS

原报告中的核心读数与真实CSV一致：

- 10bp新P6冻结BCE CAGR约55.74%、MDD约25.90%；
- 30bp旧线性约33.15%/27.69%；
- 30bp新P6约29.63%/42.71%；
- 30＋128约33.84%/32.71%。

“同信号各方案对B0直接的周均增量区间均跨零”与 `paired.csv` 一致；所有完整配对统计已重算。

报告明确将本批限定为冻结方向信号向新执行名单的迁移，没有把收益改善称为BCE新篮子预测更准，也披露2026非全年、已读市场、多seed不等于独立市场、无多重比较校正。因此未发现需要因本次数值核验推翻的主结论。

## 六、已披露局限，不列为新增缺陷

- 幸存股票池、回溯行业与供应商复权无历史版本。
- 券源、保证金、税费和真实开盘成交未验证。
- 缺失已持仓收益记平，受阻或无开盘退出使用估值代理，不携带真实受阻退出订单。
- 本次账本中的 `missing` 合计188，`exit_blocked_or_absent` 合计882；这是跨策略、跨费档持仓事件计数，不能当作独立股票事件数。它说明既有代理限制实际发生，不是新增披露的机制缺陷。
- P4候选seed42原权重被清理、保留评分与来源链的例外已写入P4原协议；本次没有恢复该权重或重新前向。
- 原始产物仅本机，未部署，历史结果不能证明未来收益。

## 七、待核问题与停止结论

1. `30cdf674…` 到底对应哪个帮助器原件、实际调用函数是否不同：**unknown**。
2. 完整历史源码闭包及环境是否可恢复：**未验**。
3. 原始日行情全量准确性、供应商PIT、真实券源与交易：**未验**。
4. 七家族所有成员训练与OOF边界、排名生成、全部锁的深层重算：**未验**。
5. 本次未独立检查全逐股交易事件、未干预其它训练或远端任务。目标产物数值通过不等于实时运行状态检查。

本审查支持保留原报告的描述性数字和谨慎候选结论；建议以 **WARN / provisional** 归档，单列F1，禁止将其写成“收益计算已失效”或“完整依赖冻结已通过”。

未执行修复、重训、完整逐股回放或深层父训练重验。主要剩余风险是历史来源闭包不足及既有数据/成交代理限制。
