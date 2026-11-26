# ARIS 项目内研究技能

日期：2026-11-21 Asia/Shanghai。范围：三个显式调用的项目适配版，不安装完整研究管线、独立 CLI、MCP、定时器或自动更新。

## 使用入口

| 调用 | 用途 | 上游来源 |
| --- | --- | --- |
| `$aris-experiment-audit <批次路径>` | 协议、源码、锁、产物、报告完整性审计 | experiment-audit |
| `$aris-result-to-claim <结果文档>` | 结论与原始证据逐项对应 | result-to-claim |
| `$aris-claim-challenge <结论与批次>` | 最强反对意见及逐项证据答辩 | kill-argument |

技能位于 `.agents/skills/`，在下次对话回合由宿主发现；本次直接读取已安装文件执行。`agents/openai.yaml` 设置 `allow_implicit_invocation: false`，仅显式使用。可通过删除本次三个技能目录卸载，不影响训练或数据。删除前按安装清单确认目录及本地修改。

## 项目兼容规则

项目规则的单一来源仍是根 AGENTS.md、[文档入口](INDEX.md)、[研究经验](research_lessons.md)、[归档规则](research_recording.md)和所选批次的有效登记。技能用于检查这些规则的实际执行，不替代它们。当前用户指令优先。

- 本组技能只审查用户指定范围。审查者读取原始文件并做有限 CPU 核验；写入仅限本次新报告、审计证据和按既有规则更新的导航/台账/实验树。目标协议、源码、配置、数据、权重、选择锁、结果、队列和既有报告保持不变；审计前后核对目标 SHA256。只读是行为约束，并非操作系统级隔离。
- 沿用原切分、标签成熟、候选池、seed、训练预算、费用与选轮/阈值规则。已读历史保持已读历史身份；审查通过不使它恢复为未读测试，也不证明未来收益。
- 新发现写独立审计记录；修复、补实验、换方向或改变协议不由技能自动执行。新实验需按项目原流程另行登记并获得任务授权。
- 所有判断引用可检查路径、位置或数据键。区分已确认错误、已披露限制、未验证疑点；无法核验记 unknown/unavailable。同家族新上下文审查仍为 provisional；确定性检查单列。
- 使用宿主现有原生审查 agent；本地适配流程明确要求新审查 agent 时才委派，继承宿主模型设置。无审查能力就报告缺项，不假装跨模型审查。报告保留提示、原始答复、已核文件、哈希与限制。

## 来源与改动

上游：<https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep>，固定提交 `4ba94ae2a1c1fbbb14858750dd8764cabf6c28bd`（MIT）。安装清单：`.aris/quant-install.json`。每个技能的 `references/upstream-SKILL.md` 与 LICENSE 保留未修改来源；它们是溯源材料，不继续加载其助手脚本、自动路由或隐含写入步骤。

通过 skill-installer 的路径验证和复制函数安装三个来源目录，再将原文归档为参考，写入上述可独立运行的适配流程。不是完整原版 ARIS 安装，也不声称验收了它的完整管线。

审阅源码后处理了以下冲突：上游完整安装器会写 AGENTS 的受管块；result-to-claim 会转向补实验/状态与 wiki 写入；experiment-audit 将失败视为建议继续的标记；kill-argument 有理论论文门槛；默认模型和 Bash/MCP 依赖与本宿主未必一致。本版使用现有目录和原生工具，审计失败不能用于支持受影响结论，删除自动续研、额外台账和固定模型依赖。
