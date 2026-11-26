# 2026-11-21 SCNet 小文件与重启验收原件

日期/时区：2026-11-21 / Asia/Shanghai。状态：小文件端到端测试完成；GPU 训练尚未验证。
操作入口：[远端训练手册](../../scnet_notebook_runbook.md)。这是基础设施操作证据，不是模型实验，没有新增研究队列、模型指标或实验树节点。

## 实测结论

目标 Notebook：`2611101611147918` / `2120066740007739393`；无卡模式，0.5 核 CPU、2GB 内存。文件 API 和现有 Jupyter 会话可用，转接容器 SSH 后以本机私钥认证为 root。TUN/全局代理保持开启。

| 验收 | 结果 | 原件 |
| --- | --- | --- |
| 上传并读回四个文件的 SHA-256 | PASS | [上传结果](upload_result.json)、[文件清单](manifest.json) |
| 私钥认证、执行脚本、写结果 | PASS，run_count=1，uid=0 | [第一次执行](run_1.json) |
| 下载第一次结果 | 与执行结果一致 | [重启前下载](download_before_restart.json) |
| 保存环境关机后再次开机 | 主机名由 `…-22548` 变为 `…-87108` | 两次执行记录 |
| 重启后四文件哈希、上次结果 | PASS，上次计数仍为 1 | [重启读回](reboot_files.json) |
| 重启后再次公钥认证/执行 | PASS，run_count=2，uid=0 | [第二次执行](run_2.json) |
| 下载第二次结果 | 与第二次执行结果一致 | [重启后下载](download_after_restart.json) |
| 最后关机 | 控制台确认“已关机”，“保存环境”开启 | 会话工具观察；未另存带认证数据的 HAR/屏幕录像 |

本次远端文件位置：

- `/root/private_data/codex_e2e_20261121_3c49/`：`probe.py`、`input.json`、`fixture.bin`、`result.json`。
- `/root/codex_e2e_20261121_3c49/system_marker.txt`：系统盘保存测试。
- `/root/.ssh/authorized_keys`：补入用户提供的公钥，权限 600，`.ssh` 为 700；重启后认证验证成功。

本次只上传公钥，私钥留在本机。公钥指纹：`SHA256:p58ZWFk2a7v+6udmJpLk2t0azWoUr2PNHt1Vu9m3bxs`。

## 归档与复用

本目录包含测试脚本、夹具和结果，不依赖本机临时目录。原工作副本位于 `C:/Users/14815/AppData/Local/Temp/scnet_e2e_20261121_3c49/`；归档按字节复制，未修写旧结果。

[archive_manifest.json](archive_manifest.json) 是其余十二份原件的 SHA-256。它不包含本 README；[manifest.json](manifest.json) 是上传前四文件的 SHA-256。中文 JSON 63 字节，二进制 256 字节，系统标记 24 字节，Python 1,353 字节。

[verify_via_jupyter.py](verify_via_jupyter.py) 是最终成功运行的本机连接器快照，含当时的 session、浏览器可执行文件缓存位置、私钥路径、代理端口、固定测试目录和测试断言。复用方法见手册第 5 节；它不会开关机或上传文件，不能独立代表整套流程，也不能原样当成训练启动器。

其连接机制：在已登录 Jupyter 页面创建一个自有终端，以带当前 Cookie 的 WebSocket 临时转接容器 22 端口；本机 Paramiko 使用私钥完成认证。Cookie 只在运行时内存使用，没有写入此归档。终端命令通道约 60 秒，适合检查或启动后台任务。

代码中 `_closed`、socket timeout 转换和独立 nonce 已包含实际排障修正。转接仍出现过 EOF/认证后断连，核对未产生重复任务后人工重试，最终测试成功。该成功不是稳定性或无人值守承诺。

## 公网入口诊断的边界

页面最新命令与用户提供的 `ssh.zzai.scnet.cn:58222`、`houselyn.2120066740007739393` 一致。OpenSSH、Paramiko 均遇到服务器版本信息返回前断连；Google/Cloudflare/AliDNS 返回 `42.228.13.144`。容器 `sshd -t` 为 0，回环地址和容器 IP 均能返回 OpenSSH banner。

另做过 Mihomo 仅监听本机的临时 `DIRECT` 转发对照，日志确认 `using DIRECT`，且当时 mode=global、tun=true、GLOBAL 节点不变；直连也返回空 banner。对照后恢复原运行配置、移除临时端口，并核对配置文件未变。无需为日常连接重复此诊断。

一段 25 秒容器 22 端口抓包观察记录为 0；这些诊断只保留会话观察摘要，未归档原始包、代理日志或含 token 的平台日志。因此只能支持“普通公网路径未打通、网页路径可用”，不能宣称已取得平台侧具体拒绝原因。缺失 authorized_keys 是已修复的第二个问题，不是公网握手断连的既证根因。

未测试：有卡开机、GPU/DCU 计算、大文件、长时间训练、断网恢复、跨设备训练状态恢复。最后没有启动正式训练。归档文件已放入仓库工作区，未自动提交或推送 Git。
