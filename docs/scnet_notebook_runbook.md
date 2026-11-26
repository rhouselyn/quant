# SCNet Notebook 远端训练操作手册

更新：2026-11-21，Asia/Shanghai。用途：开关机、传代码/数据、远端执行、取回产物、恢复训练。入口：[文档导航](INDEX.md)；实测原件：[连接与重启验收](evidence/20261121_scnet_notebook_e2e/README.md)。

需要电脑关机后仍能监控、自动关机和暂存结果时，使用已部署的[腾讯云常驻监控](scnet_cloud_monitor.md)。下面的本机浏览器/SSH 转接保留为手动操作及排障路径；服务器日常监控不需要本机浏览器或独立 AI agent。

## 1. 已验证范围与当前限制

本次完成的是**无卡模式的小文件端到端验收**：开机 → 上传 → 读回 SHA-256 → 私钥认证 → 执行 Python → 下载结果 → 保存环境关机 → 重启 → 核对文件/公钥 → 再认证、执行、下载 → 保存关机。

| 项目 | 2026-11-21 的证据与边界 |
| --- | --- |
| 网页 | `https://www.scnet.cn/ui/console/index.html#/notebook` |
| 实例 | `2611101611147918`，ID `2120066740007739393`，华中一区 A 区 / 113 组 |
| 实测资源 | 无加速卡，0.5 核 CPU、2GB 内存；界面显示无卡配置费用 ¥0/时，不据此推断其它费用 |
| 公网 SSH | 页面命令为 `ssh -p 58222 houselyn.2120066740007739393@ssh.zzai.scnet.cn`；代理、明确 DIRECT 两条路径均在服务器版本信息返回前关闭 |
| 已用连接 | 已登录 JupyterLab → 终端 WebSocket → 容器 `127.0.0.1:22` → Paramiko 公钥认证为 `root` |
| 文件与代码 | 中文 JSON、256 字节二进制、1,353 字节 Python、系统盘标记；上传后及重启后四个文件哈希均一致 |
| 重启 | 容器主机名改变；持久化目录、已保存的系统盘文件、公钥和上次结果均保留；脚本运行计数由 1 变为 2 |
| 网络设置 | TUN 与全局代理保持开启，原 GLOBAL 节点不变；临时 DIRECT 诊断通道已移除 |
| 结束状态 | 本次测试最终保存环境并确认页面“已关机”；这只是带日期快照，后续操作须重新查看状态 |

GPU/DCU 实训、大文件、长连接、无人值守重连及训练断点恢复尚未在此实例验收。网页 SSH 转接曾在认证后/打开命令通道时断连，人工核对后重试成功。公网入口异常的具体责任点未定位；容器缺公钥与公网握手失败是两个独立问题，补公钥没有修复公网入口。

## 2. 开始前核对

1. 先读本次所选训练批次的协议、配置、数据 manifest、验证锁和队列；本手册不授权新增训练、改变切分或扩大预算。恢复口径见[完整状态恢复](research_20261113_standard_execution.md#后续训练的完整状态和恢复操作)。
2. 保持用户要求的 TUN、全局代理开启。日常连接不用重做 DIRECT 对照，也不用修改 Clash 配置。记录当前代理端口，下面归档连接器的本机 HTTP 代理端口快照为 `7897`。
3. 使用 Vercel `agent-browser`，首次按其当前版本 skill 操作：

   ```powershell
   npx --yes agent-browser skills get core
   npx --yes agent-browser session id --scope worktree --prefix scnet
   ```

   每条命令带同一个 `--session`。本次为 `scnet-2602bc218ff6`。本机曾用 CLI `0.43.0` 和 Chrome `157.0.8103.79`；以后重新核对版本，不把缓存目录当永久安装位置。
4. 找到 CLI 可执行文件：优先 `Get-Command agent-browser`；本机 npx 缓存可用 `rg --files "$env:LOCALAPPDATA/npm-cache/_npx" -g 'agent-browser-win32-x64.exe'` 查找，再运行所选文件的 `--version`。后文 `$ab` 表示该绝对路径，`$session` 表示当前会话名。
5. 打开控制台并确认登录；独立浏览器首次可能需要用户手动登录/验证码。本次没有保存可跨会话复用的登录状态文件。私钥仅在本机 `C:\Users\14815\.sclaw\workspace\ai_key\id_ed25519` 使用；仓库不保存私钥、密码、Cookie 或 token。

完成条件：网页已登录，目标 ID 正确，当前开关机状态、资源占用和训练队列均已查实。

## 3. 开机与 Jupyter 登录

1. 读取最新 `snapshot -i`。已关机实例在“更多”菜单选择“无卡模式开机”；有卡训练则使用正常开机，并在确认框核对卡型、数量、资源与费用。**不要把无卡菜单用于正式 GPU 训练。** 本次没有执行有卡开机。
2. 确认后等待页面状态“运行中”，再检查附加状态是否为“无卡模式开机”。`wait --text` 只表示网页文本出现，不能代替后续服务/设备探测。
3. 点“JupyterLab”，列出标签页并选中实际 Jupyter 页面。包装页 `#/instance?...` 可能暂时只有加载图；已有 Jupyter 标签页有时仍可正常访问。
4. 读取 `get url`；本次实际地址为 `https://n-2120066740007739393.zzai.scnet.cn:58043/jupyter-forward/2120066740007739393/lab/tree/root`。以后从页面重新取地址，不能自行猜测端口。
5. 在启动页打开终端，执行 `hostname; whoami; pwd`。本次身份 `root`、目录 `/root`；旧指南中的 `/workspace` 不适用于此次登录结果。

所有按钮 ref 只用于当前页面快照；菜单和确认框有异步更新，读取新快照后再点击。处理遮挡通知或调整视口，不强点遮挡控件。

完成条件：网页确认为目标模式，Jupyter 页面/终端可用，容器身份已记录。有卡训练还必须通过第 6 节的设备检查。

## 4. 目录、上传和下载

| 位置 | 用途 |
| --- | --- |
| `/root/private_data/<batch>/` | 数据、冻结源码、配置、训练状态、日志、模型、结果；主要持久化位置 |
| `/root/...` 等系统盘 | 依赖与临时环境；关机时需保存环境，受平台保存大小等限制，不作为唯一产物备份 |
| `/root/group_data`、`/root/public_data` | 团队/平台共享内容；先检查权限，不能假设可写 |

每批独立建目录。上传前记录本地 SHA-256，上传后读回并比对；以同样方式下载结果。大数据传输尚未验收，正式训练前须验证整份数据快照，不用小文件成功代替大文件验收。

### 小文件的已验证 API 方法

在**实际 Jupyter 标签页**执行 JavaScript。API 基址从当前页面的 `/jupyter-forward/<实例ID>/` 得到，下面仅示例本次实例。

- 新目录：`PUT <base>api/contents/root/private_data/<batch>`，JSON `{"type":"directory"}`；父目录须存在，已有目录先查实用途。
- 上传文件：`PUT <base>api/contents/<path>`，JSON `{"type":"file","format":"base64","content":"<本地文件字节的base64>"}`。
- 读回/下载：`GET <base>api/contents/<path>?format=base64`，解码响应的 `content`，按原字节校验 SHA-256。
- JSON 文本结果也可 `GET ...?format=text` 后解析 `content`。

写请求带 `Content-Type: application/json` 和 `X-XSRFToken`，后者从当前页面 `_xsrf` Cookie 解码取得。认证仍使用已登录浏览器；不会把私钥送给网站。

下面是单文件上传模板；先通过上面的目录 API 创建 `<batch>`，并替换本地、远端文件路径。目标已存在时模板会停止，避免无意覆盖。

```powershell
$localFile = 'C:/path/to/script.py'
$file = @{
  path = 'root/private_data/<batch>/script.py'
  content = [Convert]::ToBase64String([IO.File]::ReadAllBytes($localFile))
} | ConvertTo-Json -Compress
$js = @"
(async()=>{
  const file=$file;
  const base='/jupyter-forward/2120066740007739393/api/contents/';
  const xsrf=decodeURIComponent((document.cookie.split('; ').find(x=>x.startsWith('_xsrf='))||'').slice(6));
  const check=await fetch(base+file.path+'?content=0');
  if(check.status!==404) throw Error('Target exists or cannot be checked: '+check.status);
  const r=await fetch(base+file.path,{method:'PUT',headers:{'Content-Type':'application/json','X-XSRFToken':xsrf},body:JSON.stringify({type:'file',format:'base64',content:file.content})});
  if(!r.ok) throw Error('Upload failed '+r.status);
  const got=await(await fetch(base+file.path+'?format=base64')).json();
  const bytes=Uint8Array.from(atob(got.content),x=>x.charCodeAt(0));
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');
  return {path:file.path,bytes:bytes.length,sha256:sha};
})()
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($js))
& $ab --session $session eval -b $encoded
Get-FileHash -LiteralPath $localFile -Algorithm SHA256
```

完成条件：所有指定输入的远端字节哈希与本地 manifest 一致；下载结果可解析、退出码与必需产物一致。

## 5. 命令执行与已验证的 SSH 转接

优先用网页终端做初始探测；需要公钥认证时可参考[实测连接器快照](evidence/20261121_scnet_notebook_e2e/verify_via_jupyter.py)。它是测试原件，**固定执行本次 `probe.py`，不是通用训练命令行工具**。

复用时将快照复制到新批次目录，逐项核对并替换 `AB`、`SESSION`、`ORIGIN`、`BASE`、本机代理端口和私钥路径。浏览器当前标签页必须是对应 Jupyter 页面。跨机器先检查是否安装 `paramiko`、`websocket-client`；它们在本次本机已存在，未增加项目依赖。

连接器通过当前浏览器创建一个自有终端，Cookie 只在本机进程内存里使用；在这个终端临时转接容器 `127.0.0.1:22`。私钥在本机 Paramiko 中签名，容器端需已登记对应公钥。此次 `/root/.ssh/authorized_keys` 原先缺失，已补公钥，目录/文件权限为 `700/600`，重启后认证成功。

连接器中的 `client.exec_command(...)` 以及紧随其后的测试 JSON 断言/输出保存是本次验收专用部分。改成批次命令时，用已上传的短启动脚本替换该部分，例如：

```python
_, stdout, stderr = client.exec_command(
    'bash /root/private_data/<batch>/start_train.sh', timeout=20
)
out, err = stdout.read().decode(), stderr.read().decode()
code = stdout.channel.recv_exit_status()
print(out, err)
if code:
    raise RuntimeError(f'remote launcher exited {code}')
```

先用只读命令验证修改后的连接器，再提交启动动作。归档转接有约 60 秒寿命，适合短命令；长训练必须脱离终端运行。命令超时/EOF 是结果未知，不能自动重放启动、删除或覆盖命令；先检查 PID、命令行、锁、日志和产物，确认未启动才重试。

关闭连接时清理本次创建的终端，不关闭别人的终端。桥接 socket 的 `_closed` 属性、`queue.Empty` 转 `socket.timeout`、每次独立 nonce，以及终端 raw 模式恢复均是实测连接器的必要细节，复用时保留。

完成条件：只读命令确认容器身份，公钥认证成功，启动脚本退出码已取得；启动成功仍不等于训练完成。

## 6. 正式 GPU/DCU 训练前的验收（待实测）

1. 正常有卡开机后核对页面卡型/数量、计费和自动停机时刻。此实例展示过“异构加速卡 BW”，不能直接按 NVIDIA CUDA 环境准备。
2. 记录 `python --version`、`python -m pip freeze`、Torch/驱动/DTK 版本，检查 `/dev/kfd`、`/dev/dri`，按实际设备选择 `hy-smi` 或 `nvidia-smi`；不盲目安装会覆盖厂商环境的 Torch wheel。
3. 从终端运行下面的最小设备检查，并保存输出；这是待执行模板，本次无卡验收未运行它：

   ```python
   import torch
   print(torch.__version__, torch.version.cuda, torch.version.hip)
   assert torch.cuda.is_available(), 'accelerator unavailable'
   print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
   x = torch.ones((32, 32), device='cuda')
   assert torch.allclose(x @ x, torch.full_like(x, 32))
   torch.cuda.synchronize()
   print('ACCELERATOR_SMOKE_PASS')
   ```

   PyTorch 的 ROCm/DCU 环境也可能使用 `torch.cuda` 接口；还须确认本项目算子兼容，不能仅据 API 名称认定 NVIDIA。旧记录出现过 DTK 动态库路径问题，遇到导入错误按当前实际安装路径处理，不照抄历史 `LD_LIBRARY_PATH`。
4. 上传冻结源码、登记配置和数据快照，核对逐项哈希与设备内存需求；执行一个独立输出目录的小样本前向/反向/保存/恢复测试，验收通过才跑正式批次。正式预算、数据/验证/测试边界继续以该批登记为准。

## 7. 启动、监控、恢复与结束

正式训练把**已有登记命令**写入远端 `train_command.sh`。对本项目 weekly runner，已存在的命令结构是：

```bash
python -u scripts/run_weekly_architecture.py train \
  --root <registered_batch> --dev-data <validation_snapshot> \
  --device cuda --cfg <registered_cfg> --run <registered_run>
```

这些占位符必须从所选批次填写；其它训练入口沿用自己的登记命令，不强行改走 weekly runner。用独立 `start_train.sh` 启动后台进程并返回，训练包装脚本记录真实退出码，例如：

```bash
# train_command.sh：切到冻结源码路径，再运行原登记命令。
set -eu
cd /root/private_data/<batch>/source
run=/root/private_data/<batch>/run
mkdir -p "$run"
set +e
false # 占位：替换为原登记训练命令；未替换时明确失败。
code=$?
printf '%s\n' "$code" > "$run/exit_code.tmp"
mv "$run/exit_code.tmp" "$run/exit_code"
exit "$code"
```

启动前先核对不存在同一 run 的活跃进程/持锁任务。启动脚本的关键操作是：

```bash
batch=/root/private_data/<batch>
nohup bash "$batch/train_command.sh" < /dev/null > "$batch/train.log" 2>&1 &
echo "$!" > "$batch/launcher.pid"
```

远端实际 `start_train.sh` 还须落实本批已有的防重入/锁要求；上面两段是待适配模板，不是已验收的训练调度器。后台任务是否在跑，以进程及命令行、日志更新时间/内容推进、GPU 占用、队列状态和输出交叉核对。SSH/浏览器断开不等于训练停止；控制台关机则会终止容器进程。

中断恢复只使用含模型、优化器、EMA、随机数等的完整 `training_state.pt`，不是仅权重文件。旧进程退出并核对配置/数据/源码/环境后，在原登记命令末尾加 `--resume`；跨此 DCU 与其它 GPU 的数值等价和恢复兼容性须另验收。

完成后验收真实退出码、队列状态、checkpoint、指标和所需报告；下载产物并校验哈希。要关机时，先让活跃训练正常结束或按既定协议保存完整状态；页面确认“保存环境”开启后关机，最后看到“已关机”才算完成。正式长任务不要照搬本次测试结束就关机的动作。

本次仅保存了小文件；保存环境的系统盘容量限制按当时页面重新核对，大数据/权重以持久化目录及本地校验备份为准。长训练前还须登记本机睡眠、网络中断、平台最长运行时间及检查点间隔的处理办法。

## 8. 故障分层与交接

| 现象 | 已知事实与下一步 |
| --- | --- |
| 公网入口在 banner 前关闭 | 尚未验证密钥；不要用删 known_hosts、换算法或重复加公钥解释。查入口链路、平台转发/访问控制；本次没有平台侧拒绝日志 |
| 容器无 `sshd` 或 22 端口不监听 | 用网页终端检查 `/usr/sbin/sshd -t`、进程、监听、本地 banner，再按官方说明修复 |
| `Permission denied (publickey)` | 此时才查用户、授权公钥、文件/目录权限和主机密钥；对照指纹，不上传私钥 |
| Jupyter WebSocket/转接 EOF | 先确认命令是否产生结果或进程，再重连；不对训练启动自动重试 |
| 页面没有 WebMCP 工具 | 本次工具目录为空，直接使用 agent-browser 的网页操作；WebMCP 不修复 SSH 网络问题 |

交接必须包含：实例当时状态、是否有活跃训练、当前批次及冻结路径、最后成功日志/产物、下一条命令、未验收项。页面登录会过期，归档中的主机名/端口/session/cache 路径都是快照。

官方参考：[Notebook 功能](https://www.scnet.cn/help/docs/mainsite/ai/notebook/function-introduction/) · [启用 SSH](https://www1.scnet.cn/help/docs/mainsite/ai/notebook/function-introduction/enable-ssh/index.html) · [SSH 登录](https://www1.scnet.cn/help/docs/mainsite/ai/notebook/function-introduction/SSH/) · [agent-browser](https://github.com/vercel-labs/agent-browser)。
