#!/usr/bin/env bash
# Daily swing pipeline (Mac/Linux). Schedule after 16:30 IST; 18:30 IST recommended.
# The pipeline itself skips NSE holidays and weekends.
#
# cron (crontab -e):   CRON_TZ=Asia/Kolkata
#                      30 18 * * 1-5 /path/to/Stock_Screener/swing/scripts/run_daily.sh
# (macOS cron ignores CRON_TZ: use local time, e.g. 18:30 IST = 13:00 UTC = 06:00 PT.)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${SWING_PYTHON:-$HOME/anaconda3/envs/screener/bin/python}"
LOG_DIR="$REPO/swing/storage/logs"
mkdir -p "$LOG_DIR"
cd "$REPO"
"$PY" -m swing.main daily >> "$LOG_DIR/daily_$(date +%Y%m%d).log" 2>&1
