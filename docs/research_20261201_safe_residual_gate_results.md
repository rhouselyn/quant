# 共同尺度残差安全门结果

日期/时区：2026-12-01 20:10，Asia/Shanghai  
记录ID：`safe-residual-gate-v1`；父实验：`surrogate-residual-suite-v1`  
状态：complete；协议：[共同尺度残差安全门](research_20261201_safe_residual_gate_protocol.md)  
代码/环境：冻结目录 `outputs/surrogate_residual_suite_v1/attempts/a003/source`；Python 3.11.7、NumPy 1.26.4、pandas 2.1.4、PyArrow 23.0.1  
数据与边界：五seed锁定P6/P6-Muon分数；2018拟合→2019验证、2018–2019拟合→2020验证，锁后回放已读2021+历史  
历史暴露：2019、2020及2021+均非新的独立测试；2021+只作锁后描述，不参与lambda选择

状态：2026-12-01 完成。有效 attempt `a003` 的预检和评价作业均 `done`、退出码0；锁定 \(\lambda=0\)，因此2021+ SAFE与BASE净收益、换手及全部组合指标精确一致。当前 baseline 不改，本残差路线停止扩展。

协议见 [共同尺度残差安全门](research_20261201_safe_residual_gate_protocol.md)。机器产物在 `outputs/surrogate_residual_suite_v1/safe_gate`，冻结源码和输入哈希在 `attempts/a003`。

## 方法

固定a002的P6-Muon基准、原P6结构代理和投影输入，只把分别标准化的HIER改为共同尺度：

\[
score=z(base)+\lambda z(u_{group}+u_{stock}),
\quad \lambda\in\{-0.25,-0.125,-0.0625,0,0.0625,0.125,0.25\}.
\]

多、空两腿共享一个 \(\lambda\)。2019折仅用2018拟合投影，2020折仅用2018–2019拟合；非零候选必须在两折中都达到 LS50/10bp Sharpe 至少 `BASE+0.05`、周均净收益至少 `BASE+1bp`，否则精确回退0。

## 滚动验证结果

正残差在两个相邻年份的方向不稳定。表中增量均相对同折BASE。

| 折 | lambda | 年化 | MDD | Sharpe | 周均净收益 | 周均增量，L8区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 0 | 14.48% | 11.08% | 1.275 | 27.65 bp | 0 |
| 2019 | 0.0625 | 25.30% | 9.25% | 2.007 | 45.47 bp | +17.82 [-0.20, 28.40] bp |
| 2019 | 0.125 | 30.67% | 7.04% | 2.450 | 53.61 bp | +25.96 [-4.10, 49.60] bp |
| 2019 | 0.25 | 30.58% | 4.37% | **2.652** | 53.30 bp | +25.64 [-11.29, 57.09] bp |
| 2020 | 0 | **18.38%** | **7.86%** | **1.392** | **34.60 bp** | 0 |
| 2020 | 0.0625 | 15.61% | 9.56% | 1.037 | 30.63 bp | -3.97 [-14.47, 20.47] bp |
| 2020 | 0.125 | 9.05% | 11.38% | 0.654 | 19.15 bp | -15.45 [-31.44, 9.57] bp |
| 2020 | 0.25 | 14.49% | 10.38% | 1.033 | 28.42 bp | -6.18 [-34.22, 11.69] bp |

2019按Sharpe偏好 \(\lambda=0.25\)，2020偏好 \(\lambda=0\)。所有负lambda在两折都低于BASE；所有正lambda在2020都降低Sharpe和周均净收益。因此没有非零候选同时过门，`qualified_lambdas=[]`。

## 锁后历史与判决

锁定 \(\lambda=0\) 后，2021+ LS50/10bp 的 BASE 与 SAFE 均为：年化18.45%、MDD14.08%、Sharpe1.261、周均净收益35.16bp。全部三本组合、双费用的逐周净收益和换手在 `atol=1e-12` 下相同。

这回答了“拟合后是否至少持平”：非零修正在样本外没有持平保证，但把零修正做成显式、跨折放行门，可以保证最终发布策略持平。本批实际触发了该保险，而不是发现稳定的新信号。

结论限定为当前结构代理和两个年度验证折。2019的正点估计说明残差并非纯噪声，但2019/2020的符号与强度不稳定；不能根据已读2021+重新选lambda，也不继续分腿、加密网格或训练adapter。以后只有新增、未读的滚动窗口持续选择同方向非零lambda，才有理由重开本路线。

验收：16项相关单元/耐久测试通过；a003工作脚本与冻结副本一致，协议哈希与manifest一致；实验树渲染检查通过。

## 证据、复现与交接

登记命令：

```powershell
$env:SURROGATE_ATTEMPT='a003'
outputs/pretrained_longshort_v1/venv/Scripts/python.exe -B -u scripts/run_surrogate_residual_suite.py register_safe
Remove-Item Env:SURROGATE_ATTEMPT
```

验收命令：

```powershell
outputs/pretrained_longshort_v1/venv/Scripts/python.exe -m pytest tests/test_surrogate_residual_suite.py tests/test_durable_research_worker.py -q
outputs/pretrained_longshort_v1/venv/Scripts/python.exe scripts/render_experiment_tree.py --check
```

版本化证据清单见 [evidence/20261201_safe_residual_gate](evidence/20261201_safe_residual_gate/README.md)。本机机器原件包括 `safe_gate/{preflight,lock,fold_metrics,test_metrics,test_paired,projection_folds,complete}`、a003 manifest/rule lock/jobs和两个worker state；完成文件保存逐文件SHA256。

完整分数、订单、逐周Parquet及输入manifest只在本机 `outputs/`，未做跨机器备份；版本库保留核心数值、规则、路径和哈希，因此能审计本次判决，但新克隆不能仅凭轻量归档完整重算。安全门批次没有运行中任务或阻塞项；最后成功产物是 `safe_gate/complete.json`。与本批无依赖的GPU恢复链在归档时仍处于 `followup/running`，未被修改。后续只有出现新增未读滚动窗口时才新建attempt；当前没有应立即执行的下一条实验命令。
