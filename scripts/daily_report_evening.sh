#!/bin/bash
# Evening daily report: 19:20 prepare, 19:30 one combined delivery.
#
# 19:20  download today's bars, build the dashboard, and compute every
#        subscriber's lot sizing (retried a few times because the A-share
#        daily interface publishes today's close with a delay).
# 19:30  send the image + caption to everyone, then each subscriber's own
#        sizing as a second message.
#
# Each step takes its own short-lived lock, so the Friday 19:45 pipeline
# (weekly_qq.sh) is never blocked.
set -u
cd /root/quant || exit 1

LOG=/root/quant/daily_report.log
PY=/usr/bin/python3
SEND_AT="today 19:30"

publish_shared_market() {
    local rc=$?
    local raw="/root/quant/data/akshare_580_daily/daily_raw/daily.parquet"
    run "$PY" /opt/hbx/current/publish_review.py "$raw"
    /usr/bin/systemctl start --no-block hbx-market.service >> "$LOG" 2>&1
    return "$rc"
}

trap publish_shared_market EXIT

run() {
    /usr/bin/flock -w 1200 /tmp/quant_pipeline.lock "$@" >> "$LOG" 2>&1
}

rc=1
for i in 1 2 3; do
    echo "[evening] prepare attempt $i at $(date '+%F %T')" >> "$LOG"
    run "$PY" -u scripts/daily_report.py --slot evening --prepare --quiet-skip
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "[evening] prepared on attempt $i" >> "$LOG"
        break
    fi
    if [ "$rc" -ne 2 ]; then
        echo "[evening] prepare hard failure rc=$rc, stop" >> "$LOG"
        exit "$rc"
    fi
    [ "$i" -lt 3 ] && sleep 180
done

# one combined delivery at 19:30 regardless of when preparation finished
target=$(date -d "$SEND_AT" +%s)
now=$(date +%s)
if [ "$now" -lt "$target" ]; then
    sleep $((target - now))
fi

if [ "$rc" -eq 0 ]; then
    echo "[evening] sending at $(date '+%F %T')" >> "$LOG"
    run "$PY" -u scripts/daily_report.py --send-pending
    exit $?
fi

# bars never arrived: a single skip notice, no retry spam
echo "[evening] no bars by 19:30, sending skip notice" >> "$LOG"
run "$PY" -u scripts/daily_report.py --slot evening
exit $?
