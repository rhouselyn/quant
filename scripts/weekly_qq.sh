#!/bin/bash
# Weekly job (cron: Friday 19:45 CST, after the 19:00 daily report): refresh last week's data, score the
# fused 5-seed book, apply the §21.8 baseline stack rules (long: buffered
# Top-20 within Top-100; short: skip-and-fill on the liquid q4+q5 pool with
# the quarter's margin-eligibility list, exit circle bottom-30), size both
# legs to equal weight in lots vs outputs/live_sizing.json, and send the
# stock list with lot counts to the owner via the QQ bot.
set -u
cd /root/quant
PY=/usr/bin/python3
TARGET=qqbot:c2c:35C2C6F27D21E5DAD77BA679E9C2EA23
LOG=/root/quant/weekly_cron.log

# Alerts go through the official QQ API (qq_media).  The openclaw CLI cannot
# deliver to qqbot targets ("no configured channels detected") — using it here
# silently dropped every alert since ~2026-11-09.
alert() {
  $PY -c "import sys; sys.path.insert(0, 'scripts'); from qq_media import send_text; print('alert', send_text(sys.argv[1], sys.argv[2]))" "$TARGET" "$1"
}

{
  echo "=== weekly run $(date '+%F %T') ==="
  mkdir -p outputs/state_archive
  [ -f outputs/live_state_base30.json ] && cp outputs/live_state_base30.json outputs/state_archive/live_state_$(date +%F_%H%M%S).json
  $PY -u scripts/live_pipeline.py --force \
    --runs outputs/abl2000_base_r2023 outputs/abl2000_base_r2023_s43 \
           outputs/abl2000_base_r2023_s44 outputs/abl2000_base_r2023_s45 \
           outputs/abl2000_base_r2023_s46 \
    --prev-runs outputs/abl2000_base_r2021 outputs/abl2000_base_r2021_s43 \
           outputs/abl2000_base_r2021_s44 outputs/abl2000_base_r2021_s45 \
           outputs/abl2000_base_r2021_s46 \
    --cache-dir data/live_580_fri_ak2000 \
    --raw-dir data/sw_file_20/raw_ak2000 \
    --refresh-cmd "$PY scripts/update_akshare_data.py --now {anchor} --skip-fin" \
    --top-n 20 --short-n 10 --pool-k 100 --short-exit-k 30 \
    --state outputs/live_state_base30.json \
    --out-dir outputs/live_base30
  rc=$?
  if [ $rc -ne 0 ]; then
    alert "老仙女：周度量化任务失败(rc=$rc)，日志在 /root/quant/weekly_cron.log"
    echo "pipeline failed rc=$rc"
    exit $rc
  fi
  BOOK=$(ls -1 outputs/live_base30/live_book_*.json | sort | tail -1)
  PREV=$(ls -1 outputs/live_base30/live_book_*.json | sort | tail -2 | head -1)
  if [ "$PREV" = "$BOOK" ]; then PREV=""; fi
  $PY -u scripts/qq_send_book.py "$BOOK" ${PREV:+--prev-book "$PREV"} --target $TARGET
  send_rc=$?
  if [ $send_rc -ne 0 ]; then
    # The pipeline succeeded but the book never reached QQ (2026-11-13:
    # qq_send_book.py died on the openclaw call and nothing alerted).  Alert
    # through the official API so the failure is visible even when the send
    # itself is what broke.
    alert "老仙女：周书已生成($BOOK)但QQ发送失败(rc=$send_rc)，日志在 /root/quant/weekly_cron.log"
    echo "send failed rc=$send_rc"
  fi
  echo "=== done $(date '+%F %T') book=$BOOK ==="
} >> $LOG 2>&1
