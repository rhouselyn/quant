# quant — agent 工作手册

新会话先读 **[项目文档导航](docs/INDEX.md)**：按任务找到有效协议、经验、实现和证据。Agent 自动入口为 [AGENTS.md](AGENTS.md)。

## 0. 开始工作

1. 研究任务先核对导航中的批次协议；实盘任务再读 [模型与策略基线](docs/baseline_monopen.md)。两者分别验收。
2. GPU任务按现有资源串行调度；启动前查进程与锁。CPU分析和下载按资源占用并行。
3. 查 [实验台账](docs/experiment_ledger.md) 和 [研究经验](docs/research_lessons.md)。历史负结果是带条件的证据；重新尝试要说明新的假设或实现差异。

## 1. 目录地图

| 想要 | 去哪 |
| --- | --- |
| 当前研究组合 baseline 与冻结成员 | [文档导航中的当前组合入口](docs/INDEX.md) |
| 当前基线：模型配方 / 策略规则 / 冻结读数 / 变更纪律 | `docs/baseline_monopen.md` |
| 所有实验判决、更正、否决理由 | `docs/experiment_ledger.md` |
| 实盘部署：服务器、cron、资金、上线流程 | `docs/live_deployment.md` |
| 数据维护与缓存口径 | `docs/akshare_pipeline.md` |
| 模型实现 | `docs/hierarchy_implementation.md`、`src/quant_mvp/hierarchy*.py` |
| 训练 / 集成 / 打分 | `scripts/run_monopen_arm.py`、`scripts/ensemble_best_window.py`、`scripts/merge_seed_runs.py`、`src/quant_mvp/live_score.py` |
| 验证门（DSR/PBO/bootstrap） | `scripts/validation_harness.py`、compare app `/api/harness` |
| 多权重对比（**别写一次性脚本**） | `dashboard/compare_app.py`（8502） |

## 2. 历史策略管道命令（v2研究命令见文档导航）

```bash
# 单臂训练 + ens3 + 报告（42 为主，43/44 为副）
python scripts/run_monopen_arm.py --config configs/<arm>.yaml --run <name> --seed 42 --no-browser

# 跨 seed 融合（3seed 融合书 = 回测对比标准口径）
python scripts/merge_seed_runs.py merge_<name>_3seed <run>_ens3 <run>_s43_ens3 <run>_s44_ens3

# 实盘选轮（新版本上线前必跑；live_selection.json 由 live_score 自动读取）
python scripts/reselect_epochs.py --base <run> --valid-end 1187

# 实盘打分：单版本 / 双版本融合（不传 --prev-runs = 旧行为）
python scripts/live_pipeline.py --force --no-download --prev-runs <prev_run> <prev_s43> ...

# 面板：单实验 8501，多权重对比 8502
python dashboard/app.py --port 8501 && python dashboard/compare_app.py
```

## 3. 服务器（细节见 `docs/live_deployment.md`）

腾讯云 **152.136.96.212**，`/root/quant`，无 GPU 只打分。cron 周日 08:00 跑
`scripts/weekly_qq.sh` → `live_pipeline.py` → `qq_send_book.py` 推送 QQ。
scp 同步时**上传与启动分两条 ssh**（同一条里 `&` 会断开后写空文件），传完对 md5。

## 4. 经验、执行结果与归档

统一遵循 [研究记录与归档规则](docs/research_recording.md)：协议和结论进入 `docs/`，原始机器产物留在 `outputs/<batch>/`，跨实验经验合并到 [研究经验](docs/research_lessons.md)，台账与导航添加指针。私有memory只缓存链接，不作为唯一证据。

## 5. 判断实际执行

配置、数据manifest、选轮lock、实际日志与完整输出交叉核对；只看配置不足以证明正确执行。统计不确定性按本次配对序列估计，旧实验的固定bps阈值不能套用到新比较。历史报告与当前状态按 [导航](docs/INDEX.md) 区分。

## 6. 数据缓存（最易踩错）

- `data/sw_580_observed_features_2000_fri_path30/` = **canonical**（akshare hfq，1399 周；
  服务器与 abl2000 系列用它）。
- `data/sw_580_observed_features_2004_fri_path30/` = d128h4 系列的 2004 起点缓存。
- **不要用 yahoo 早年复权数据下 2020 年前的收益类结论**（见 `data-pipeline-conventions`）。
- `data/`、`outputs/` 不进版本库；缓存构建是覆盖性操作，先读 `docs/akshare_pipeline.md`。

## 7. 历史状态快照（2026-11-05，不代表现在）

- 策略层基线已冻结：双年双版融合（`abl2000_base_r2021` + `abl2000_base_r2023`）。
- 本地在训 `abl2000_base_r2021` × 5 seed（服务器缺这一版，融合还上不了）。
- 服务器仍跑单版本 r2023；融合上线 = 传权重 → `weekly_qq.sh` 加 `--prev-runs` →
  平行观察 4-8 周（步骤见 `docs/live_deployment.md` §6）。
