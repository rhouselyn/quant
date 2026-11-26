# 腾讯云常驻监控与 SCNet 自动收尾

日期：2026-11-21，Asia/Shanghai。基础连接见 [SCNet 操作手册](scnet_notebook_runbook.md)。本页记录独立部署、任务完成契约和两阶段回传清理；具体运行证据见 [腾讯云验收归档](evidence/20261121_scnet_cloud_monitor/README.md)。

## 部署位置与职责

腾讯云 SSH 配置别名为 `tencent-qqbot`，主机 `152.136.96.212`。新建独立系统账号 `scnet-monitor`，程序及浏览器都在 `/opt/scnet-monitor/`，常驻服务为 `scnet-monitor.service`。没有修改现有 qwent-cloud、qwent-mcp、cloudflared 的配置或重启它们；验收保留了其 MainPID/启动时刻对照。

这不是独立 AI agent，不调用 LLM API，也不需要 Codex 常驻：

```text
systemd → Python 状态机 → agent-browser 无头 Chromium
                            ├─ 超算控制台：读状态、关机、仅无卡开机
                            └─ Jupyter：读取任务状态及产物
```

代码：[monitor.py](../deploy/scnet_monitor/monitor.py)；新服务单元：[scnet-monitor.service](../deploy/scnet_monitor/scnet-monitor.service)。浏览器为独立复制的既有 Chromium 可执行文件，没有复制其它服务的用户配置，也没有改动系统 Chrome 或全局 npm。浏览器工具固定为 `agent-browser 0.43.0`，安装在本目录的 `runtime/`。

监控程序不保存或使用超算 SSH 私钥。账号登录由 agent-browser 的认证 vault 完成，密码不在程序、配置或归档中。浏览器 profile 和 vault 放在独立账号私有目录中；这是可访问账号的凭据，只允许该账号/管理员读取，不能打包进代码归档。登录失效时可尝试 vault 登录一次，验证码或认证失败需要人工处理，不会让模型自行猜测。

服务启用开机启动，使用 Nice=10、CPUQuota=50%、MemoryMax=900M；完成回传后关闭浏览器，空闲只保留监控进程。状态目录仍保留少量清单和确认记录；结果中转文件回传确认后删除。浏览器、程序和登录会话是必要运行文件，不随结果清理。

## 自动流程及完成条件

1. 读取登记任务清单，观察 Jupyter 持久化目录中的 `completion.json`。全部任务 ID 必须匹配，每项都要 `state=complete`、`exit_code=0`，且 `writers_done=true`，才认定完成。
2. 持久化完成清单，控制台选择关机，核对“保存环境”开启，等待真实状态“已关机”。
3. 仅用“无卡模式开机”重新启动；确认窗口必须包含“无加速卡”，等待“运行中/无卡模式开机”。程序没有有卡开机功能。
4. 从 Jupyter 下载清单列明的产物到腾讯云 `spool/<job_id>/`，核对每个文件大小和 SHA-256，原子发布中转清单。
5. 再次保存环境并关机，状态进入 `awaiting_ack`。此后无需本机在线，也不会占用超算 GPU；结果暂存在腾讯云，等待本机回传确认。
6. 本机取回每个文件、重新计算哈希并写本地清单/确认记录后，才发送确认。腾讯云再次核对中转文件未变化、没有额外文件或符号链接，然后删除这批中转文件，状态进入 `cleaned`。

GPU 空闲、单个进程退出、SSH 断开均不是完成条件。确认缺文件、任务失败或状态未知时不会冒充完成。页面/API 变化或认证失败会记录错误，不能承诺这种情况下仍一定成功关机；正式付费任务应另外在平台配置明确的自动停机截止时间作为费用兜底。

本机电脑可以全程关机：监控和超算关机在腾讯云完成。电脑开机后再运行回传命令；在它确认前，腾讯云保留唯一中转副本。

## 目录和任务契约

| 腾讯云位置 | 内容 |
| --- | --- |
| `config.json` | 固定控制台、实例 ID、从页面确认的 Jupyter URL 和轮询间隔；没有密码 |
| `jobs/<job_id>.json` | 登记要监控的任务集合 |
| `states/<job_id>.json` | 阶段、完成清单、观测次数及本机确认 |
| `spool/<job_id>/` | 临时回传文件；本机确认成功后删除整个空目录 |
| `last_error.json` | 最近一次错误类型/时间；可能是历史错误，当前阶段以 states 为准 |
| `profile/`、`.agent-browser/` | 私有浏览器与登录凭据；不归档、不公开 |

任务 ID 和产物名称仅支持字母、数字、下划线、点和连字符，不能有目录跳转或路径分隔符。首版为一个固定 Notebook 的串行监控器：控制台必须只有唯一目标实例行，出现歧义时停止操作；不并发驱动同一浏览器。

任务登记示例：

```json
{
  "id": "registered-batch-id",
  "remote_dir": "root/private_data/scnet-monitor-registered-batch-id",
  "tasks": ["seed42", "seed43", "report"]
}
```

任务生产方将完成清单写到远端 `/<remote_dir>/completion.json`，先写临时文件、flush/fsync 后原子替换。产物必须先保存完成并计算哈希，最后才置 `writers_done=true`：

```json
{
  "job_id": "registered-batch-id",
  "tasks": [
    {"id": "seed42", "state": "complete", "exit_code": 0},
    {"id": "seed43", "state": "complete", "exit_code": 0},
    {"id": "report", "state": "complete", "exit_code": 0}
  ],
  "writers_done": true,
  "artifacts": [
    {"name": "metrics.json", "size": 123, "sha256": "此处填写真实64位SHA-256"}
  ]
}
```

以上为格式示例，不能把示例长度/哈希用于真实任务。清单的任务全集须覆盖这个实例上的全部受控工作，不能遗漏还在运行的其它队列。现有训练程序尚未接入这一完成清单；正式使用前按所选批次实现适配并验收。它不会自动发现所有未登记的训练，也不会自动部署或启动项目的 GPU 任务。

[test_worker.py](../deploy/scnet_monitor/test_worker.py) 仅是无卡验收夹具：两项顺序小任务，35 秒左右，生成 512KiB 二进制和一个 JSON；带独占启动锁。不能拿它的成功标记替代正式训练/指标验收。

## 本机取回与自动清理

在仓库根目录运行，目标目录建议每批独立：

```powershell
python scripts/collect_scnet_results.py `
  --host tencent-qqbot `
  --job <job_id> `
  --dest outputs/scnet_returns/<job_id>
```

本机使用已有 SSH 配置和 `ssh/scp`，不传输超算私钥。收集器：[collect_scnet_results.py](../scripts/collect_scnet_results.py)。

它会拒绝覆盖内容不同的本地文件；下载使用临时文件，大小和哈希通过才发布。全部文件核验完成后保存 `return_manifest.json`、`return_receipt.json` 并通过 SSH 发送确认。腾讯云的清理动作只针对这批白名单中转文件，不递归删除其它目录，也不删除超算训练原件。如果本机下载或校验失败，不发送删除确认；网络在确认后断开时，应先查 states/local receipt，避免误认为需要重跑训练。

结果在腾讯云积压期间会占用磁盘；首版设定单文件最多 16MiB、整批最多 128MiB，并至少保留 1GiB 空闲空间。超限时关闭无卡回传实例、进入 `needs_attention`，保留超算原件，不能假报回传成功。此限制是避免全文件 base64 API 耗尽现有服务器内存/磁盘；本次实测最大单文件 512KiB，大模型/大数据分块回传待实现和验收。

## 查看状态、停用和凭据维护

```powershell
ssh tencent-qqbot 'systemctl status scnet-monitor.service --no-pager'
ssh tencent-qqbot 'cat /opt/scnet-monitor/states/<job_id>.json'
ssh tencent-qqbot 'journalctl -u scnet-monitor.service -n 30 --no-pager'
```

只停用本监控服务：`systemctl disable --now scnet-monitor.service`。这不会替你关闭当前超算任务，需先核对实例状态。不要重启 qwent 或 cloudflared 来修复本监控。

每次重新配置登录时，以 `scnet-monitor` 身份并设置 HOME、XDG_RUNTIME_DIR、XDG_CACHE_HOME、AGENT_BROWSER_SOCKET_DIR 到本目录运行 CLI。凭据通过 `auth save ... --password-stdin` 输入，登录使用 `auth login scnet --no-navigate`；不要把密码写进 shell 参数、配置或仓库。认证 vault 和浏览器 profile 只在腾讯云本机存储。

本次没有改本机 TUN 或全局代理；腾讯云直接访问超算网页。服务不开放新的公网管理端口，不安装或运行额外 LLM agent。浏览器配置与账号登录过期、网页改版、付费 GPU、长任务、大文件均有各自验收边界，不能把这次无卡演示写成全部已验证。
