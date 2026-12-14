# 冰封黄白线 V5.16

从仓库根目录运行 `python dashboard/hbx/app.py`，打开 [本地预览](http://127.0.0.1:8516/hbx/)。给服务进程提供 `DEEPSEEK_API_KEY` 后，兑换次数即可使用「开始分析」。页面从上往下显示当日判定、量价变化、结构与观察条件，以及图表和逐项公式证据。置信依据为最新已收盘日线。

本地启动使用仓库的沪深京名单快照。服务端同步通过 AkShare 读取交易所当前 A 股名单，按仓库的申万一级行业审核表归类，无匹配的证券列在「未分类」。页面支持按股票代码或名称跨行业搜索。日线统一用 AkShare 新浪前复权口径，最多使用最近 450 根。北京时间 15:05 前剔除当天日线。个股停牌或行情源未给出当天日线时，页面显示实际数据日期。

公式逐日递推。EMA 和 SMA 以窗口起始值初始化，首个 ATR 的第一根日线用当日高低差。黄线需要 114 根日线，首个完整判定需要 115 根。复权、预热长度和行情商都可能影响与其他软件的逐点比较。图中 34、35、36 沿用原公式含义。ATR 两侧独立分档，每侧每根日线最多绘制一个色点。

## 兑换和次数

一次成功生成扣 1 次。行情、公式或解读失败时退回本次次数。额度由服务器记在兑换码名下，同一码可在不同浏览器共用。浏览器记住当前使用的码，页面展示尾号，输入另一个码可随时切换。管理员直接在账本所在机器执行发码和作废命令。发码时只打印一次明文，数据库保存哈希。作废后立即停止接受该码的新分析请求。

原版已兑换的码保留剩余次数，在新版输入原码即可共享。如果旧浏览器曾合并多个码，迁移按先兑换先消费分配旧余额。

```powershell
python dashboard/hbx/credits.py issue 10 --count 2
python dashboard/hbx/credits.py revoke <兑换码>
```

固定面额为 1、5、10、20、50、100 次。腾讯云部署使用下列命令，由有服务器管理权限的人通过 SSH 执行。

```sh
runuser -u hbx -- env HBX_LEDGER=/var/lib/hbx/costs.sqlite3 python3 /opt/hbx/current/credits.py issue 10
runuser -u hbx -- env HBX_LEDGER=/var/lib/hbx/costs.sqlite3 python3 /opt/hbx/current/credits.py revoke '<兑换码>'
```

老仙女的 HBX 发码管理员也可在 QQ 私聊发送 `1t`、`5t`、`10t`、`20t`、`50t`、`100t`。QQ 命令按发件人和消息 ID 去重。每个码发出即带有对应次数，设备间使用同一余额。发码管理员由服务器的 `/opt/hbx/conf/qq-admins.json` 管理。

DeepSeek 费用记在服务端账本，本地为 `outputs/hbx/costs.sqlite3`，云端为 `/var/lib/hbx/costs.sqlite3`。按接口实际返回的 Token 用量和公开人民币费率估算。可能处于峰段的调用记录包含节假日差异的估算区间。实际扣款以模型平台账单为准。[DeepSeek 官方定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

## 私有用量后台

同一账本中的 `page_views` 记录网页打开，`analysis_debits` 只记最终扣次，`calls` 保留历史模型调用及费用估算。刷新计为一次新的打开，打开本身扣 0 次。以随机页面标识关联同一页内的成功分析，兼容未传页面标识的旧页面与直接 API 请求。页面级统计从该版本上线开始。

Agent 可通过 SSH 获取只读 JSON。也可将 HTML 输出保存成私人本地快照，重新运行命令便可刷新。

```powershell
ssh tencent-qqbot 'HBX_LEDGER=/var/lib/hbx/costs.sqlite3 python3 /opt/hbx/current/usage_report.py'
ssh tencent-qqbot 'HBX_LEDGER=/var/lib/hbx/costs.sqlite3 python3 /opt/hbx/current/usage_report.py --html' |
  Set-Content -Encoding utf8 outputs/hbx/private-usage.html
```

## 腾讯云运行

[呱邻国 HBX](https://gualingo.dpdns.org/hbx/) 通过 Gualingo 的 `hbx_proxy` 路由转发到本机 `8516`。独立服务 `hbx-web.service` 使用 `hbx` 系统账号。API 密钥通过权限为 0600 的 `/etc/hbx/config` 注入。原站路由更改前的备份位于 `/opt/hbx/backup/main.py.pre-hbx-20261204`。

周一至周五，北京时间 19:20 的老仙女晚报继续走原准备和发送流程。结束时发布一份只读的 580 股原始日线快照，并由同一入口后台启动 `hbx-market.service`。共享任务对已覆盖股票只取 AkShare 前复权因子，其余股票取完整前复权日线。网页优先读共享市场库，个股缺数据时按需获取并入库，供同日后续分析和夜间任务复用。

每日批次冻结名单、复盘快照、源文件哈希与环境。进度写入 `/var/lib/hbx/market.sqlite3`，单股通过校验后单独提交，失败重试跳过同批已完成的股票。通过 systemd 启动可复用排他锁。更新代码时新增版本目录，保留正在使用的版本直到当日运行结束。

```sh
systemctl status hbx-market.service
journalctl -u hbx-market.service -n 40 --no-pager
```
