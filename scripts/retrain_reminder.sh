#!/bin/bash
# Bi-annual retrain reminder (server cron: 0 8 4 11 * = every Nov 4, 08:00).
# Sends the QQ reminder only when >= 690 days have passed since the last
# vintage-training marker; otherwise exits silently (odd years).
# Marker: outputs/.last_vintage_train (YYYY-MM-DD, written when a queue finishes).
set -u
cd /root/quant
TARGET=qqbot:c2c:35C2C6F27D21E5DAD77BA679E9C2EA23
OC=/usr/local/bin/openclaw
MARKER=outputs/.last_vintage_train

last=$(cat "$MARKER" 2>/dev/null || echo 2000-01-01)
days=$(( ($(date +%s) - $(date -d "$last" +%s)) / 86400 ))
if [ "$days" -lt 690 ]; then
  echo "retrain reminder skipped: last vintage $last ($days days ago)"
  exit 0
fi

MSG="老仙女提醒：双年续训节拍到点（上次训练 $last，已 ${days} 天）。本周末该训下一版
abl2000_base_r2025（train_end=1348，训练止于 2025-10，5 seed 串行约 2.5 小时，
模板 tmp_base_r2021_queue.py 换配置）。训完对每个 run 跑
python3 scripts/reselect_epochs.py --base <run> --valid-end <最后标注bar>，
再把 weekly_qq.sh 的 --runs/--prev-runs 换成 r2025/r2023 各五个，平行记录 4-8 周。
详见 docs/live_deployment.md 与 docs/experiment_ledger.md §23。"
$OC message send -t "$TARGET" -m "$MSG"
echo "retrain reminder sent (last $last, ${days}d)"
