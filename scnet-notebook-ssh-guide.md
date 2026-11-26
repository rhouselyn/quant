# SCNet Notebook SSH 连接说明（供任意 AI / 自动化代理使用）

> **2026-11-21 更正入口：** 本文下方是 2026-11-10 的历史记录。后续远端操作先读 [当前操作手册](docs/scnet_notebook_runbook.md) 和 [端到端验收](docs/evidence/20261121_scnet_notebook_e2e/README.md)。本次系统 OpenSSH 能正常输出版本并建立 TCP；公网入口仍在握手前断开，不能沿用“客户端已损坏”的归因。已验证的替代路径是 Jupyter 网页通道转接容器 SSH，登录目录为 `/root`。GPU 训练尚未验收。

> 本文所有步骤均已在本机实测通过（2026-11-10），非推测。
> 适用场景：需要以非交互方式登录 SCNet Notebook 容器实例、推送脚本、取回执行结果。

---

## 1. 连接参数

| 项 | 值 |
|---|---|
| Host | `ssh.zzai.scnet.cn` |
| Port | `58222`（每个实例不同，以控制台"SSH 登录指令"为准） |
| 用户名 | `houselyn.2120066740007739393`（**不是 root**，格式为 `<账号名>.<账号ID>`） |
| 容器内身份 | 登录后 `id -un` 显示 `root` |
| 认证 | 密码（明文，见实例 SSH 页面）或公钥 |
| 默认工作目录 | `/workspace` |

**不要把密码硬编码进脚本或仓库。** 通过环境变量传入，见第 3 节。

---

## 2. 2026-11-10 的系统 ssh 故障记录（历史）

当时将本机 `C:\Windows\System32\OpenSSH\ssh.exe`（OpenSSH_9.5p2）的下列现象归因为客户端损坏；该判断不适用于 2026-11-21 的实测：

```
ssh -V        → 无任何输出，退出码 255
scp           → 同样退出码 255、零输出
```

连版本号都打不出来，说明该客户端在本机无法初始化（与网络、密钥无关，`ssh.scnet.tech:22` 当时是可达的）。
当时因此改用 **paramiko**（本机 `C:\Users\14815\anaconda3` 已自带，无需安装）。当前应按新的分层诊断核对客户端、入口、容器服务和认证，不把这段历史记录当作禁止使用系统 SSH 的规则。

同理，系统 ssh 无法非交互输入密码，这也是必须用 paramiko 的第二个原因。

---

## 3. 快速开始（3 步）

### 第 1 步：设置密码环境变量（仅当前进程有效，不落盘）

PowerShell：

```powershell
$env:SCNet_SSH_PASSWORD='<实例密码>'
$env:PYTHONWARNINGS='ignore'      # 屏蔽 paramiko 的 Blowfish 弃用告警
```

### 第 2 步：跑一条命令

```powershell
cd C:\Users\14815\.sclaw\workspace
python ssh_exec.py --host ssh.zzai.scnet.cn --port 58222 `
  --user houselyn.2120066740007739393 `
  --command "hostname; id -un; nproc"
```

预期输出（实测）：

```
EXIT=0
===== STDOUT =====
crdnotebook-2120066740007739393-houselyn-39483
root
128
```

### 第 3 步：推送脚本并取回结果

```powershell
python ssh_exec.py --host ssh.zzai.scnet.cn --port 58222 `
  --user houselyn.2120066740007739393 `
  --script probe_env.sh
```

执行机制：本地脚本内容经 `exec_command("bash -s")` 的 stdin 送入远端 bash，输出与退出码原样回传。

---

## 4. 最小可复制实现（内联到任意 AI 的代码里）

不依赖工作区文件，20 行即可：

```python
import os, paramiko

def ssh_run(script_text, host="ssh.zzai.scnet.cn", port=58222,
            user="houselyn.2120066740007739393", timeout=20):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, port=port, username=user,
              password=os.environ["SCNet_SSH_PASSWORD"],
              timeout=timeout, banner_timeout=timeout, auth_timeout=timeout,
              look_for_keys=False, allow_agent=False)
    try:
        stdin, stdout, stderr = c.exec_command("bash -s", timeout=120)
        stdin.write(script_text.replace("\r\n", "\n").encode())
        stdin.flush()
        stdin.channel.shutdown_write()
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        return stdout.channel.recv_exit_status(), out, err
    finally:
        c.close()
```

注意 4 个必须项：
1. `look_for_keys=False, allow_agent=False` —— 否则会尝试本地密钥/agent，拖慢或报错。
2. `AutoAddPolicy()` —— 平台主机密钥会轮换，固定指纹会直接失败。
3. `replace("\r\n", "\n")` —— Windows 换行会让远端 bash 报 `$'\r': command not found`。
4. `stdin.channel.shutdown_write()` —— 不关闭写端，远端 `bash -s` 会一直等输入直到超时。

---

## 5. 已知坑与对策（全部实测）

| 现象 | 原因 | 对策 |
|---|---|---|
| `ssh -V` 退出 255、零输出 | 本机 OpenSSH 客户端损坏 | 改用 paramiko |
| 密码无法自动输入 | 系统 ssh 需 TTY | paramiko 密码认证，环境变量传参 |
| 偶发 `Error reading SSH protocol banner` | 网关侧握手断连，TCP 通但 banner 为空 | 间隔 5–6 秒重试 1–2 次即可，非配置问题 |
| `ImportError: librocm_smi64.so.2` | `LD_LIBRARY_PATH` 缺 `/opt/dtk-26.04/.hyhal/rocm_smi/lib` | 见下方修复 |
| `hy-smi` 同样报该库缺失 | 同上 | 同上 |
| `libhsa-runtime64.so` / `libhydmi.so` 加载失败 | 无卡模式未挂载驱动设备 | 预期行为，忽略 |
| `torchvision` 缺失 | 镜像未预装 | `pip install torchvision` |
| 无卡模式下 CPU 矩阵乘极慢（1024³ ≈ 6.95s，0.31 GFLOP/s） | 疑似单线程/BLAS 未生效或 CPU 限额 | 有卡模式下再复核 |

**torch 导入修复（必做）：**

```bash
export LD_LIBRARY_PATH=/opt/dtk-26.04/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
# → 2.9.0 False
```

---

## 6. 环境事实（实测，可直接引用）

| 项 | 值 |
|---|---|
| 容器主机名 | `crdnotebook-2120066740007739393-houselyn-39483` |
| 内核 | Linux 5.15.0-25-generic x86_64 |
| CPU | Hygon C86，128 核 |
| 内存 | 503 GiB |
| 磁盘 | overlay 1.8T（已用 493G / 28%） |
| sshd | `/usr/sbin/sshd`，`0.0.0.0:22 LISTEN`（无需手动启动） |
| Python | 3.11.9 |
| torch | 2.9.0（需修 `LD_LIBRARY_PATH`） |
| DTK | `/opt/dtk` → `/opt/dtk-26.04` |
| 加速卡（无卡模式） | 无 `/dev/kfd`、`/dev/dri`，`cuda avail: False`、0 卡 |

---

## 7. 无卡模式 vs 有卡模式

- **无卡模式**：适合装环境、传数据、调 SSH、写脚本。无加速卡，任何 GPU 探针必然失败，**这是预期而非故障**。
- **有卡模式**：需要真正的算力测试时切换。切换后端口可能变化，需重新取 SSH 登录指令。

有卡模式下应补测（当前尚未执行，标记为待验证）：

```bash
hy-smi                      # 或 nvidia-smi，看卡型/显存/驱动
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.device_count())"
# 4096x4096 fp32 matmul，统计 TFLOPS
```

---

## 8. 安全建议

1. **轮换密码**：本实例密码曾以明文出现在对话记录中，建议在 SSH 页面重置。
2. **优先改用公钥**，可省掉密码传递：

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo 'ssh-ed25519 <你的公钥>  <注释>' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

3. 共享本文档给其他 AI 前，确认其中不含真实密码（本文档已刻意使用占位符）。
4. 用完可清理 `authorized_keys` 中临时追加的公钥。

---

## 9. 随文档附带的文件

| 文件 | 作用 |
|---|---|
| `ssh_exec.py` | 连接器：支持 `--command` 单条命令、`--script` 推脚本执行 |
| `probe_env.sh` | 只读探针：CPU/内存/磁盘/sshd/加速卡/Python-torch 一览，不改动系统 |
