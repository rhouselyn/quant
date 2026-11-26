---
name: quant-book
description: 周度量化多空书与账户参数（金额/融券保证金比例/现金预留/手数/重发书）。当主人提到"金额、账户、保证金、手数、多空书、持仓书、重发"等话题时使用。
---

# 周度量化书操作

所有命令在 `/root/quant` 下执行（`cd /root/quant && python3 ...`）。
数字一律来自脚本输出，不要自己心算手数或金额。

## 查看当前配置和最新书

    python3 scripts/set_sizing.py show

把输出的两行（配置行、最新书行）原样转述给主人。

## 修改账户参数（改完自动重算最新书并打印摘要）

    python3 scripts/set_sizing.py set --capital 600000       # 账户金额，单位元
    python3 scripts/set_sizing.py set --margin-rate 1.5      # 强制统一融券保证金比例
    python3 scripts/set_sizing.py set --reserve 0.05         # 现金预留比例（默认3%）
    python3 scripts/set_sizing.py set --long-frac 0.45       # 手动指定腿名义/账户
    python3 scripts/set_sizing.py set --borrow-fee 0.10      # 借券费率（年化）

- 主人说"金额改成60万"→ `--capital 600000`（万×10000，"50w"=500000）。
- **不传 `--margin-rate` 时按个股表**（data/margin_ratio/，akshare 平安证券口径，
  仅深市；沪市回落监管下限 100%）。主人说"我的券是150%保证金"就 `--margin-rate 1.5`。
- 不传 `--long-frac` 时自动 = 1/(1+融券比例)×(1-预留)，即用满账户。
- 改完要直接重发 QQ 就加 `--send`。

## 重发最新书

    python3 scripts/qq_send_book.py "$(ls -1 outputs/live_base30/live_book_*.json | sort | tail -1)"

## 注意

- 金额单位是**元**，别把"60万"写成 60。
- `set` 输出里出现"腿预算已夹到…"是资金模型保护（占款 ≤ 账户×(1-预留)）。
- 融券保证金比例监管下限是 100%（2024-07 起），不是 80%——80% 是**融资**比例。
  所以多空等权时两腿各 ≈ 账户的一半，不会因为融券"省保证金"而放大。
- 每周日 08:00 cron 自动跑管线并推送 QQ；平时只改参数**不会**触发推送，除非 `--send`。
- 空头是融券：实际能不能借以券商当日券源为准，名单过滤只是交易所层面。
