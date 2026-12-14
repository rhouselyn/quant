# SCNet 高性能计算作业提交

更新于 2026-12-11（北京时间）。新批次需要服务器训练时，默认使用 SCNet 高性能计算的 Slurm 队列。已有任务按各批登记完成。旧 [Notebook 手册](scnet_notebook_runbook.md)供恢复实例和查阅旧批次使用。

## 本地命令行接入

后续日常操作优先使用 OpenSSH。2026-12-11 已配置并实测 Windows 本机别名 `scnet-bw`。SSH 登录华中一区的 Linux 登录节点后，查到作业 `1396969` 为 `COMPLETED`、退出码 `0:0`、运行 91 秒。通过同一别名用 `scp` 回传 4,710 字节的原验收包，SHA-256 与 [原登记](evidence/20261211_scnet_hpc/project-smoke/job-1396969/archive.sha256)一致。下载副本在 [本机验收目录](../outputs/scnet_bw_project_smoke_20261211/cli_verified/)。

当前密钥文件名标记有效期至 2027-01-10。续期时在华中一区 A 区（更名后为 D003）的 E-Shell 选择「SSH 连接」，核对当前主机、端口、集群用户名和新密钥有效期。私钥保存在本机 `~/.ssh`，Windows ACL 只授予当前账号访问。该别名固定当前已登记的 ED25519 主机密钥并启用严格检查。网关在自动更新辅助 RSA 主机密钥时曾返回签名错误，这个别名关闭自动更新。若平台轮换主机密钥，核对平台提供的指纹后更新本机记录。[官方集群连接说明](https://www.scnet.cn/help/docs/mainsite/hpc/cmd/connect-to-hpc/) · [密钥到期说明](https://www.scnet.cn/help/docs/mainsite/hpc/cmd/faq/)

```sshconfig
Host scnet-bw
    HostName zzeshell.scnet.cn
    Port 65032
    User houselyn
    IdentityFile ~/.ssh/scnet_huazhong_bw
    IdentitiesOnly yes
    BatchMode yes
    StrictHostKeyChecking yes
    UpdateHostKeys no
    ConnectTimeout 15
```

连接后在登录节点运行下方已实测的 Slurm 提交命令。以下是已运行过的只读查询和回传命令。

```powershell
ssh scnet-bw "hostname; sacct -X -j 1396969 -o JobID,State,ExitCode,Elapsed"
scp scnet-bw:/public/home/houselyn/bw-smoke-1396969.tgz .
```

直连凭据到期时更新密钥。需要服务端自动化时，官方 HPC OpenAPI 提供文件传输、作业提交和状态查询，推荐用单独签发的 AK/SK 授权。SSH 已能覆盖本项目的环境配置、Slurm 命令和文件传输。[官方 SCP 指南](https://www.scnet.cn/help/docs/mainsite/hpc/advanced-guide/advanced-efile/index.html) · [HPC OpenAPI 快速入门](https://www.scnet.cn/ac/openapi/doc/2.0/api/tutorials.html)

## 网页提交的验收记录

1. 打开[作业提交](https://www.scnet.cn/ui/console/index.html#/job-submit)，选择「基础模板」→「模板」→「命令行」。提交前核对「我的资源」和订单中的卡时、适用队列及到期时间。本次使用华中一区 A 区的 `hx1hdtest`，对应生效中的 50 卡时免费预付试用包。华东一区昆山的 `Agent1` 提供 CPU。平台 E-Shell 公告显示，2026-12-12 起原 A 区显示为华中一区 D003。
2. 选择约定的工作目录、节点数、每节点卡数和运行时限。已实测一次 1 节点、1 张异构加速卡 BW、16 CPU 核、1 小时硬上限。提交命令行表单后记录作业 ID；已有冻结脚本可经 E-Shell 在对应区域用 `sbatch` 提交，脚本的分区、卡型、日志和时限以当前资源与批次登记为准。[SCNet 命令行说明](https://www.scnet.cn/help/docs/mainsite/user-guide/use-product/job-submit/cmd.html)
3. 从「作业管理」核对状态、工作目录和标准输出，E-Shell 用 `squeue -j <job-id>` 查运行队列，用 `sacct -j <job-id>` 查退出状态。提交时选择独立 attempt 的持久目录。作业结束后，通过华中一区「文件管理」取回产物并校验。

2026-12-11 试跑 `1396804` 通过网页提交和 Slurm 执行验收。Slurm 记录 `COMPLETED`、`0:0`，页面显示运行 3 秒，生成标准日志及 `scnet-smoke.ok`。任务访问到 DCU 设备节点，且默认 `python3` 导入 torch 时返回 `ModuleNotFoundError`。因此结果只验收了提交、调度和产物链。工作目录为 `/public/home/houselyn/BASE/STDIN_1211_000549`。[作业详情](https://www.scnet.cn/ui/console/index.html#/job-detail/current?clusterId=20091&user=houselyn&jobId=1396804) · [原始脚本和日志](evidence/20261211_scnet_hpc/job-1396804/)

## BW 环境与项目单卡实测

已验收环境位于 `/public/home/houselyn/quant_envs/bw25042_py311_a002`。计算节点加载 `compiler/dtk/25.04.2`，使用 Python 3.11.5、PyTorch `2.5.1+das.opt1.dtk25042`、HIP `6.3.25405` 和 SciPy `1.14.1`。厂商构建号从 Python 发行包元数据读取，`torch.__version__` 返回 `2.5.1`。安装脚本在登录节点运行，环境依赖和 wheel 校验见原始清单。[环境安装脚本](evidence/20261211_scnet_hpc/project-smoke/install-bw-env.sh) · [已装依赖](evidence/20261211_scnet_hpc/project-smoke/job-1396969/requirements.lock.txt) · [厂商 wheel SHA-256](evidence/20261211_scnet_hpc/project-smoke/job-1396969/torch-wheel.sha256) · [华中 BW 软件栈实例](https://www.scnet.cn/help/docs/mainsite/ai/practice/application/reservoir/index.html)

作业 `1396969` 在 `hx1hdtest` 的单张 BW 上运行 91 秒，Slurm 为 `COMPLETED`、`0:0`。用冻结的 P6 真实 580 股快照，每轮执行一个 16 锚点的批。连续两轮和从第一轮完整检查点另起进程续训的损失均为 `1.8960640430`、`0.6248285770`，模型、优化器、EMA 教师、最佳模型和保存的随机数状态逐项完全一致。第二轮确实更新参数。三份训练状态的文件 SHA-256 及锁释放已在远端核验，原件位于 `/public/home/houselyn/quant-p6-bw-a003/result`。前一次作业 `1396930` 在首批更新后因验证期 Spearman 缺少 SciPy 退出，已在新环境中修正。[验收回执](evidence/20261211_scnet_hpc/project-smoke/job-1396969/result/verification.json) · [Slurm 记账](evidence/20261211_scnet_hpc/project-smoke/job-1396969/sacct.txt) · [产物校验](evidence/20261211_scnet_hpc/project-smoke/job-1396969/remote-integrity.txt)

### 完整提交命令

在华中一区 Linux 登录节点执行。下例复用已验证环境，从相同的冻结包创建一个全新的 attempt。若目录已存在，换一个新编号。验收脚本固定一节点、一张 BW、16 CPU 核和 15 分钟上限。

```bash
set -euo pipefail
scnet_root=/public/home/houselyn
attempt="$scnet_root/quant-p6-bw-a004"
env_dir="$scnet_root/quant_envs/bw25042_py311_a002"
source_tar="$scnet_root/quant-p6-bw-input-a003.tar.gz"
bundle_tar="$scnet_root/aris_p6_full_availability_20261207/p6_full_availability_bundle.tar.gz"

printf '%s  %s\n' \
  47515f8d7c57fdb6330eba1b5a468fc26f0746b73348f5a37569115a137eb185 "$source_tar" \
  c77fac02d3be8d0c6a89b13ea88be3f220b2a5506ea2074484715d9cd5aaea2c "$bundle_tar" \
  | sha256sum -c -
mkdir -- "$attempt"
tar -xzf "$source_tar" -C "$attempt"
cd -- "$attempt"
sha256sum -c source.sha256
mkdir bundle
tar -xzf "$bundle_tar" -C bundle
bash -l check-bw-env.sh "$env_dir" "$PWD/environment.sha256" > environment.check.log 2>&1

sbatch --parsable run-p6-smoke.slurm "$env_dir" "$PWD/bundle" > slurm.jobid
cat slurm.jobid
```

若需在新路径重建环境，解包并校验脚本后在登录节点运行 `bash -l ./install-bw-env.sh <环境绝对路径>`，待 `install.status` 为 `exit=0` 再运行上面的环境检查和提交命令。首次下载与安装实测约 6 分钟。

```bash
job_id=$(cut -d ';' -f 1 slurm.jobid)
squeue -j "$job_id"
tail -n 30 "slurm-$job_id.out" "slurm-$job_id.err"
# 队列中结束后在同一 attempt 目录检查
sacct -X -j "$job_id" -o JobID,State,ExitCode,Elapsed
cat result/verification.json result/exit_code
sha256sum -c result/artifacts.sha256
flock -n result/lock true
```

### 正式研究批次

- 已验收的是 P6 小样本及同一 Slurm 作业内跨 Python 进程的断点恢复。同一厂商构建对注意力算子记录了未编译 memory-efficient attention 的提示，扩大批量前用对应模型、窗口和批量实测显存和吞吐。跨 Slurm 作业恢复需要在该批的冻结协议中另行验收。
- 正式批次复用经验证的 DTK/venv 和 Slurm 提交方式，入口、数据、预算、依赖及结果文件采用该批登记。设备门和恢复门达标后再提交正式训练。
- 沿用[耐久执行政策](durable_execution_policy.md)。将批次登记中的源码、配置、数据和恢复命令冻结到独立 attempt，核对远端 SHA-256，保留注册的验证集和测试边界。把依赖和失败阻断落实到调度器及持久状态。正式启用前验证调度器退出或超时后的恢复、实际依赖放行、心跳推进、退出码和产物一致性。作业在 Slurm 中运行，登录节点用于准备、提交和查状态。
- 每个 attempt 记录分区、作业 ID、分配卡数、时限、可用卡时、工作目录、日志、阶段状态和结果校验清单。完成时同时核对退出码、必需产物、写者退出和资源释放。

## 旧 Notebook 取回

2026-12-11，旧实例 `2611101611147918` 已关机，页面的「无卡模式开机」为禁用状态。华中一区文件管理仍可直接读取相同批次的持久存储，例如 `/public/home/houselyn/aris_p6_full_availability_20261207`。该批在 Notebook 内登记为 `/root/private_data/aris_p6_full_availability_20261207`。优先在文件管理中回传并校验持久存储产物。Notebook 系统盘独有文件需要实例可访问后再核对。[SCNet 文件下载说明](https://www.scnet.cn/help/docs/mainsite/hpc/beginner-guide/download-file/)

旧集群的六份研究包已统一存入项目归档目录，共 338,496,174 字节。当前回执记录校验后的相对路径、字节数和 SHA-256。原始清单保留前三份包的远端哈希和三份早期包的初始下载位置。[归档目录](../outputs/scnet_archive_20261211/) · [当前回执](../outputs/scnet_archive_20261211/local_archive_receipt.json) · [原始回传清单](../outputs/scnet_archive_20261211/manifest.json)

P6 保留 18 组第 8 轮权重、完整训练状态、配置和预处理参数，以及开发期分数、选轮锁和完成凭据。36 份 P6 权重及状态的内部 CRC 全部通过，并与已有回放归档交叉核对六份权重及对应预处理参数。早期模型包保留 D2 骨干、D2 下游、净财富头和双周头共 11 份训练状态及相应权重。此前下载的 11 月 27 日骨干闭环、12 月 7 日 P6 结果和 12 月 8 日历史回放权重也已校验并收入 `prior_returns/`。重复输入、P6 中间轮、运行缓存和测试探针留在远端。
