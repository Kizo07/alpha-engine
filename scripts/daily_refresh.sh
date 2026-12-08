#!/usr/bin/env bash
# alpha_engine daily refresh -- ONE ordered pipeline (replaces the racing
# 18:00 LSE + 19:00 daily timers, F16):
#
#   lock (wait <= 30 min) -> LSE vendor legs (4 sources, each bounded)
#   -> factors refresh -> build (prices ingest -> new snapshot: views ->
#      dbt -> assertions -> panels -> atomic flip of data/current)
#   -> contract data/reports/status/latest_refresh.json (EVERY outcome)
#
# Budgets: whole job 3 h (unit TimeoutStartSec is a backstop above it);
# per step: lse_stocks 25 m, lse_yields 5 m, lse_fundamentals 25 m,
# lse_insider 10 m, factors 30 m, build 40 m. The LSE fetchers also carry
# in-code per-source budgets below these (graceful partial write).
# Normal run: ~12-15 min (LSE ~8-10 min / ~1,100 calls, factors ~1 min,
# build ~1-2 min).
#
# A failing step does not stop later steps (build still runs on the
# previous LSE data); the job exits with the first non-zero step code.
# Lock still held after the wait -> outcome=skipped, exit 75 (never 0).
#
# Options:
#   --job NAME     contract/log name (default daily -> latest_refresh.json;
#                  anything else -> latest_<NAME>.json)
#   --no-lse       skip the LSE vendor legs
#   --no-factors   skip the factors refresh
#   --lock-wait S  seconds to wait for the refresh lock (default 1800)
#   --budget S     whole-job wall-clock budget (default 10800)
set -u
# shellcheck source=scripts/_refresh_lib.sh
. "$(dirname "${BASH_SOURCE[0]:-$0}")/_refresh_lib.sh"

JOB=daily DO_LSE=1 DO_FACTORS=1 LOCK_WAIT=1800 BUDGET=10800
while [ $# -gt 0 ]; do
  case "$1" in
    --job) JOB=$2; shift 2 ;;
    --no-lse) DO_LSE=0; shift ;;
    --no-factors) DO_FACTORS=0; shift ;;
    --lock-wait) LOCK_WAIT=$2; shift 2 ;;
    --budget) BUDGET=$2; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

LSE_SOURCES=(lse_stocks_daily lse_yields_daily lse_fundamentals lse_insider)
declare -A LSE_TIMEOUT=([lse_stocks_daily]=1500 [lse_yields_daily]=300
                        [lse_fundamentals]=1500 [lse_insider]=600)

rl_init "$JOB" "$BUDGET"
[ "$DO_LSE" = 1 ] && rl_plan "${LSE_SOURCES[@]}"
[ "$DO_FACTORS" = 1 ] && rl_plan factors_refresh
rl_plan build
rl_lock "$LOCK_WAIT"

if [ "$DO_LSE" = 1 ]; then
  if rl_load_lse_key; then
    for src in "${LSE_SOURCES[@]}"; do
      rl_step "$src" "${LSE_TIMEOUT[$src]}" "$AE" ext refresh --source "$src" --no-sync-views
    done
  else
    for src in "${LSE_SOURCES[@]}"; do
      rl_mark "$src" 78 "no LSE_API_KEY (env or ../data_keys.txt)"
    done
  fi
fi

[ "$DO_FACTORS" = 1 ] && rl_step factors_refresh 1800 "$AE" factors refresh --no-sync-views
rl_step build 2400 "$AE" build

rl_log "--- post-refresh engine status ---"
timeout 120 "$AE" status 2>&1 | tail -20 | tee -a "$LOG"

rl_finish
