# ARIS 项目安装与冻结 BCE 批次只读审计

日期/时区：2026-11-21 Asia/Shanghai。ID：aris-readonly-audit。状态：complete，审计结论 WARN。协议：[本次范围](research_20261121_aris_readonly_audit_protocol.md)。父批：[七集成冻结BCE原协议](research_20261120_ensemble_frozen_bce_protocol.md)、[原结果](research_20261120_ensemble_frozen_bce_results.md)。

## 结论

已安装三个项目内、仅显式调用的 ARIS 适配技能：aris-experiment-audit、aris-result-to-claim、aris-claim-challenge。[使用与兼容说明](aris_research_skills.md)。保留未修改上游原文、MIT许可和固定提交来源，未安装完整ARIS管线/CLI/MCP/自动更新。根AGENTS及现有研究协议不变；本轮只新增审计证据和归档入口，并在研究经验补充来源核对规则。

本次按已安装的 aris-experiment-audit 做了一个全新上下文审查，随后由执行者独立复算并归档。**原报告数值核验通过；确认一项新增来源追溯问题，包含旧审计助手哈希不一致和实际调用依赖未完整绑定两个方面。没有证据据此否定已有收益数字。** 同家族审查语义判定为 provisional，实际精确模型名未由宿主暴露，记unknown。

增益已经体现为发现旧验收未记录的具体指纹矛盾及依赖覆盖问题；尚未证明能提高模型收益，也没有做“使用skill/不用skill”的受控效率比较。本轮耗时包含安装适配，不能推断日常成本收益。三个技能中只有实验审计完成了实批试用，其余两个通过格式/来源/调用策略核验，未做真实批次端到端试用。

## 方法与结果

保留原295周（2021-01-08至2026-10-09）、七臂、两模式、两费档和fixed_5信号；不重训、不换切分、不选新参数。历史已读，不是新独立市场测试。新审查者初始只收到原始路径和检查表；其自主提出哈希矛盾后，执行者提供更早原件指针和算术交叉核验，完整提示、跟进和原答复保留。

| 检查 | 结果与实际覆盖 |
| --- | --- |
| 安装 | 三个技能frontmatter、显式调用策略、兼容文档路径、全部安装哈希及上游原文一致性通过 |
| 输入与输出 | 原manifest的28输入、complete的4输出SHA全部匹配；报告及旧audit绑定匹配 |
| 周账本 | 8260行、28个295周策略，日期键唯一、持有区间连续、净收益和两类费用分解通过 |
| 信号与端点 | 225多/70空周仓位方向通过；审查者独立核对14个fixed50父端点逐周五字段误差0 |
| 全期/年度 | 28全期、168年度，执行者独立重算全部数值指标；最大绝对误差分别4.44e-16、2.84e-14 |
| 配对统计 | 28行mean/tail10点估计与8周5000次95%区间，执行者最大误差5.68e-14 bp；审查者独立实现最大1.71e-13 bp |
| 价格抽查 | 审查者30条有效标签覆盖30股，按HFQ实际入/退出开盘复算log收益误差0；不是全量行情验收 |
| 标签边界 | 审查者核对范围内174580条标签/170780条有效，成熟边界违规0；历史快照及内部哈希与旧audit一致 |
| 只读保护 | 原目标11文件及原manifest的28输入在核验前后匹配；目标无新增、删除或修改，源代码/协议/锁/权重未改 |

执行者的可重算记录见 [verification.json](evidence/20261121_aris_readonly_audit/verification.json)，完整审查范围和未核项见 [审查原答复](evidence/20261121_aris_readonly_audit/reviewer_raw.md)。两实现覆盖的列不同，最大误差量级区别不是检查不一致。

复算命令（仅写本次证据目录的verification.json）：

```powershell
python -B docs/evidence/20261121_aris_readonly_audit/verify.py
```

脚本先做已知两周收益/MDD及相同/常数差配对的assert自检，不导入或执行原管线main，计算线程上限2。Python/pandas/numpy版本和平台见机器记录。工作区原有大量未提交改动，本轮未提交或推送；当前Git HEAD `6b02cc27b9d1812d95fa52ae26985f9b2ffcd842` 不能替代实际源码哈希，已另存当前所查9个源码文件和指纹。

## 新发现 F1：来源指纹与依赖覆盖不完整（WARN）

`outputs/ensemble_frozen_bce_v1/audit_20261120.json:37` 记录公式帮助器SHA为：

```text
30cdf67451572c842788a449250eae65ae96202d3019e5634984732fce18c5dc
```

主脚本第9行实际导入的 `scripts/report_rolling_anchor_seeds.py` 当前SHA为：

```text
900cb4832c1429d5b6810efa237680b830c9005f04e9d223bd21ead5031f47da
```

11月18–19的四份已有结果记录也写900cb483（具体位置见原答复）。审查者检查常见换行版本仍不匹配。**可确认的是记录与现存原件不一致，不能确认审计后发生源码变更。** 未取得30cdf674原件，无法断言记录错写或实际函数改变。当前计算独立复现通过，因此不是已确认的收益错误。

主脚本第58–60行固定输入清单没有覆盖实际评价/回放/统计助手，包括 complementary_books_data、evaluate_dataset_three_year、eval_weekly_architecture、report_rolling_anchor_seeds 及其实际调用的统计实现。本次机器记录列出8个未纳入主manifest的实际助手；旧audit虽另绑定历史快照manifest并检查父批历史文件，仍未完整覆盖源码身份。仅凭原28项SHA不能宣称完整历史执行环境已冻结。

旧audit已有“不独立逐股完整回放”等限制，但没有记录此具体指纹矛盾；现有研究经验强调溯源，尚未消除此批记录缺口。本次按一个来源追溯问题归档，不把两个相关症状包装为两个独立收益漏洞。

## 冲突与保护

上游完整技能存在自动补实验、改研究状态/wiki、写入AGENTS受管块、论文专用门槛和固定模型/工具依赖，直接整包照搬会与本项目范围及归档方式产生冲突。已安装的是有来源的项目适配版：

- 根AGENTS、研究经验和原批登记继续决定研究口径，技能只负责审查；新发现只进独立报告，不重写已发布原件。
- 仅显式调用；无后台定时器、全局skill改动、自动训练/修复/扩队列或新验证集。
- 使用宿主原生新上下文审查者；相同模型家族不会被称为跨模型验收。
- 不安装上游helper依赖链；原文只归档溯源，实际执行以本地短流程为准。来源和安装文件SHA见 `.aris/quant-install.json`。

本轮原目标哈希未变，未发现对已有研究产物的破坏。技能说明是行为约束，不能承诺未来任何调用绝无误操作；本次未验证宿主下一回合的实际技能发现UI，只验磁盘结构/策略并直接读取执行。

## 下一步与限制

保留旧报告现有描述性结果及谨慎候选结论，不部署。建议后续新批次登记实际执行源码与快照身份、保存对应源码原件，并让恢复检查覆盖它们；如能取得30cdf674原件，再核对旧审计记录。这里是建议，本次不实施修复或新实验。

未重跑完整逐股交易引擎、所有父模型训练/OOF/选择锁/排名生成或BCE前向；原始行情仅抽查。固定幸存池、回溯行业与复权、券源/真实成交代理、缺失记平和仅本机存储等既有局限保留，不列新增发现。没有验证未来收益或跨模型审查一致性。

本轮审计已结束，无由本轮启动的训练/后台任务；所观察的其它P6训练和前瞻进程不属于本轮，未干预。结束报告不宣称它们的实时进度或远端状态。

## 证据与复现

[证据目录说明](evidence/20261121_aris_readonly_audit/README.md)、[安装核验](evidence/20261121_aris_readonly_audit/install_validation.json)、[审计前目标SHA](evidence/20261121_aris_readonly_audit/target_before.json)、[执行者复算脚本](evidence/20261121_aris_readonly_audit/verify.py)、[审查提示](evidence/20261121_aris_readonly_audit/reviewer_prompt.txt)、[审查原答复](evidence/20261121_aris_readonly_audit/reviewer_raw.md)、[机器判定](evidence/20261121_aris_readonly_audit/audit.json)。证据目录manifest绑定归档文件与当前源码副本；报告引用该manifest SHA另列于README。原始数据/权重未搬迁，仍仅本机、未异地归档。本次新文档可进入版本控制，但未自动提交。
