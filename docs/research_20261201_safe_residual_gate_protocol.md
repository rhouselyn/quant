# 共同尺度残差安全门协议

状态：2026-12-01 登记，attempt `a003`。这是 [a002 外部时序残差与主干输出适配](research_20261201_surrogate_residual_suite_results.md) 的单一后续，不重开外部 adapter 或 GPU 主干搜索。

## 假设与最小改动

a002 的 HIER 将 `u_group`、`u_stock` 分别截面标准化，虽保持原值空间恒等式，却改变两者相对尺度；整体 RESID 又没有显式的零修正放行门。本批只检验：保留共同尺度并给修正项一个可精确回退的共享标量，能否在滚动验证中稳定不劣于 BASE。

对多、空两腿共用同一个 \(\lambda\)：

\[
u=s-G(market,industry,alpha),\qquad
score=z(base)+\lambda z(u_{group}+u_{stock}).
\]

`u_market` 在同日为常数，故共同标准化的 `u_group+u_stock` 与整体残差排序等价；不再分别放大两个分量。候选固定为 `[-.25,-.125,-.0625,0,.0625,.125,.25]`。

## 切分、锁和门

- 2019折：仅用2018拟合结构投影，在2019回放。
- 2020折：仅用2018–2019拟合结构投影，在2020回放。
- 每折都用 LS50、10bp 比较同折 BASE。非零 \(\lambda\) 必须在两个折中同时满足 Sharpe 至少 `BASE+0.05`、周均净收益至少 `BASE+1bp`。
- 若没有非零候选同时过门，锁定 \(\lambda=0\)。这时2021+ SAFE账本必须与BASE净收益和换手逐位一致。
- 锁后才在完整2018–2020重拟合结构投影并回放已读2021+；测试不参与选 \(\lambda\)。

## 范围和停止线

固定五seed P6/P6-Muon分数、订单、交易规则和双费用。只新增CPU回放；不做分腿lambda、连续lambda优化、分量独立缩放、线性头重拟合、末层解冻、LoRA、外部token补零或新GPU作业。若安全门回退0，本路线结束，不按测试期重新选择候选。

集中worker分为 `safe_residual_a003_preflight -> safe_residual_a003_evaluate`，冻结源码、协议和全部输入绝对路径哈希，产物在 `outputs/surrogate_residual_suite_v1/safe_gate`。
