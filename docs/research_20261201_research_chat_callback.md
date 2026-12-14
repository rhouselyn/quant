# 研究流水线终态后恢复 Codex 会话

2026-12-01 Asia/Shanghai。用户要求后台独立训练，在完成后恢复会话，停止交互式分钟轮询。本次只增加执行回调，不改多视图 a003 的冻结源码、31 个研究作业、24 头训练集合或验证/测试口径。

实际状态更新：17:35首次回调已触发但失败。CLI报告`thread-store conflict ... already has an active writer`，退出码1，没有恢复原会话，也没有有效最终回复。本轮自动唤醒链未接通；原研究31作业独立成功。22:46用户查询时人工完成结果验收。原失败回调没有重发，证据见[实际失败清单](evidence/20261201_research_chat_callback_failure/manifest.json)。

## 接法

在既有集中 worker 中追加一个 CPU 作业 `multiview_a003_chat_callback_a001`，等待原 31 作业全部进入 `done`、`failed` 或 `BLOCKED`。这一步观察状态，因此使用 `order_after`；成功则读报告做独立验收，失败则定位并报告，不把失败当成研究产物可用。

执行桌面内置的 Codex 0.171.0-alpha.13.2：

```text
codex.exe exec -C <project> resume <explicit_session_id> --json -o <followup.md> -
```

提示词经 UTF-8 stdin 传入，固定当前会话 ID，不用 `--last`。复用已登录环境，不传密钥、不跳过审批或沙箱、不改变模型设置；用 `CREATE_NO_WINDOW` 启动，JSONL、stderr、最终回复与真实退出码均保留。官方支持按 ID 续接会话：[Non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode#resume-a-non-interactive-session)。

这是后台 CLI 续接原会话，不是已验证的桌面弹窗或实时 UI 推送。回复另外保存于本批回调目录，避免把 UI 是否立即刷新当成执行成功。

## 耐久与范围

入口 `scripts/resume_research_chat.py`。冻结回调 attempt 位于 `outputs/research_chat_callback_v1/attempts/a001/`，独立 manifest/job/config/prompt；原研究 attempt 保持不动，仍由系统宿主托管的同一 worker 推进，无新增轮询器或定时提醒。

回调发出前独占写 `dispatch.json`。成功需 CLI 退出 0、`thread.started` 对应指定会话、出现 `turn.completed`、无 `turn.failed` 且最终回复非空；写 `result.json` 后已完成回调不再发出。已派发但无结果的歧义中断不自动重发，保留证据后另 attempt 处理。

回调提示仅授权本轮验收、结果分析与文档归档，不自动扩训、改阈值、替换 baseline 或发消息到其它会话。它自身处于 running 时不影响原 31 研究作业已终态的核对。

## 登记时的证据与未验证项（历史快照）

- 内置 app-server 只读探针能定位当前会话的最新 rollout、工作目录和会话 ID；没有写入或提前恢复原聊天。
- 一次不保存聊天的 `exec --ephemeral --json` 实调用退出 0，收到 `QUANT_CALLBACK_PROBE_OK` 与 `turn.completed`。
- 8 项回调单元测试加既有 14 项 worker/queue 测试，共 22 项通过。覆盖成功只发一次、失败/BLOCKED 也触发、未终态拒发、错误会话/非零退出/失败事件拒绝伪成功及歧义派发不重发。
- 实验目录 `outputs/research_chat_callback_v1/probe/` 保留上述探针与 JSON 证据。首次真实终态回调尚未发生；到时须以队列终态、result.json 和 followup.md 核验，不能提前称完整链路通过。

本机大产物与登录状态未做异地备份；桌面升级若删除已固定的内置 CLI 路径，回调应失败并另 attempt 修订，不静默改用其它版本。

回调已登记到集中 inbox。版本化小文件证据见[证据清单](evidence/20261201_research_chat_callback/README.md)，完整日志与最终回复在本机 `outputs/research_chat_callback_v1/attempts/a001/run/`；首次完成回调仍待实际发生。

以上“待实际发生”为登记时快照，现由本页顶部失败更新替代。仅CLI认证成功、能读取rollout及独立调用成功，不足以证明能恢复桌面已加载的原会话。后续需要通过持有原会话的app-server做续接并验证写入路由；本轮未实现该集成，不继续用独立CLI重试，也不将失败改成成功。
