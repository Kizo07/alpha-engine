# shellcheck shell=bash
# Shared runner for alpha_engine refresh jobs (sourced, not executed).
#
#   rl_init <job> <budget_s>        log file, traps, overall wall-clock budget
#   rl_plan <step>...               declare steps (not-run steps -> null)
#   rl_lock <wait_s>                flock -w on the shared refresh lock;
#                                   still held -> outcome=skipped, exit 75
#   rl_step <step> <timeout_s> cmd  run one step under `timeout`, capped by
#                                   the remaining job budget
#   rl_mark <step> <rc> <msg>       record a step that was not executed
#   rl_finish                       write the contract, exit overall code
#
# Contract (data/reports/status/latest_refresh.json or latest_<job>.json) is
# written on EVERY outcome: ok | failed | skipped | timeout, including
# SIGTERM/SIGINT (unit timeout, stop, shutdown) and unexpected script exits.
# Exit codes: first non-zero step exit; 75 lock-skip; 124 budget timeout;
# 143/130 terminated by signal.
#
# Env overrides (tests/manual): AE_LOCK_FILE, AE (CLI path), AE_PY,
# AE_STATUS_DIR, ALPHA_ENGINE_DATA_DIR, AE_NO_FRESHNESS=1.

rl_init() {
  RL_JOB=$1
  RL_BUDGET_S=$2
  REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
  export REPO
  export PATH="$REPO/.venv/bin:$PATH"
  AE="${AE:-$REPO/.venv/bin/alpha-engine}"
  AE_PY="${AE_PY:-$REPO/.venv/bin/python}"
  local data="$REPO/data"
  if [ -n "${ALPHA_ENGINE_DATA_DIR:-}" ]; then
    case "$ALPHA_ENGINE_DATA_DIR" in
      /*) data="$ALPHA_ENGINE_DATA_DIR" ;;
      *) data="$REPO/$ALPHA_ENGINE_DATA_DIR" ;;
    esac
  fi
  RL_STATUS_DIR="${AE_STATUS_DIR:-$data/reports/status}"
  local logdir="$data/reports/logs"
  mkdir -p "$logdir" "$RL_STATUS_DIR"
  LOG="$logdir/${RL_JOB}_refresh_$(date +%Y-%m-%d_%H%M%S).log"
  RL_START=$(date +%s)
  RL_STARTED_AT=$(date -Iseconds)
  # severity gate window (alpha_engine.fetch.gate): only block-severity
  # source failures of THIS job stop its snapshot publish
  export AE_JOB_STARTED_AT="$RL_STARTED_AT"
  RL_STEPS=()
  declare -gA RL_RC=()
  RL_OUTCOME=""
  RL_REASON=""
  RL_TIMED_OUT=0
  RL_CHILD=""
  RL_CUR=""
  RL_DONE=0
  trap 'rl_on_signal TERM 143' TERM
  trap 'rl_on_signal INT 130' INT
  trap 'rl_on_exit' EXIT
  cd "$REPO" || exit 1
  rl_log "=== alpha_engine $RL_JOB refresh $(date '+%Y-%m-%d %H:%M:%S') budget=${RL_BUDGET_S}s pid=$$ ==="
}

rl_log() { echo "$*" | tee -a "$LOG"; }

rl_plan() {
  local s
  for s in "$@"; do
    RL_STEPS+=("$s")
    RL_RC[$s]=""
  done
}

rl_elapsed() { echo $(( $(date +%s) - RL_START )); }

rl_lock() {
  local wait_s=$1
  RL_LOCK_FILE="${AE_LOCK_FILE:-/tmp/alpha_engine_refresh.lock}"
  exec 9>"$RL_LOCK_FILE"
  if ! flock -n 9; then
    rl_log "lock $RL_LOCK_FILE held by another refresh; waiting up to ${wait_s}s"
    # background + wait so a SIGTERM during the wait is handled at once;
    # flock(2) locks belong to the shared open file description (fd 9),
    # so the lock taken by the child stays held by this shell.
    flock -w "$wait_s" 9 &
    RL_CHILD=$!
    wait "$RL_CHILD"
    local rc=$?
    RL_CHILD=""
    if [ "$rc" -ne 0 ]; then
      RL_OUTCOME=skipped
      RL_REASON="refresh lock still held after ${wait_s}s"
      rl_log "$RL_JOB refresh: $RL_REASON; SKIPPING (exit 75, contract outcome=skipped)"
      rl_finish 75
    fi
  fi
  rl_log "lock acquired after $(rl_elapsed)s"
}

rl_mark() {
  RL_RC[$1]=$2
  rl_log "--- step $1: not run (exit=$2): $3"
}

rl_step() {
  local name=$1 cap=$2
  shift 2
  local left=$(( RL_BUDGET_S - $(rl_elapsed) ))
  if [ "$left" -le 5 ]; then
    RL_TIMED_OUT=1
    rl_mark "$name" 124 "job budget ${RL_BUDGET_S}s exhausted"
    return 0
  fi
  local t=$(( cap < left ? cap : left ))
  rl_log "--- step $name (timeout ${t}s) $(date '+%H:%M:%S') ---"
  RL_CUR=$name
  timeout --kill-after=60 "$t" "$@" >>"$LOG" 2>&1 &
  RL_CHILD=$!
  wait "$RL_CHILD"
  local rc=$?
  RL_CHILD=""
  RL_CUR=""
  RL_RC[$name]=$rc
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    RL_TIMED_OUT=1
    rl_log "$name TIMED OUT after ${t}s (exit=$rc)"
  else
    rl_log "$name exit=$rc ($(rl_elapsed)s elapsed)"
  fi
  return 0
}

rl_on_signal() {
  local sig=$1 code=$2
  trap '' TERM INT
  rl_log "received SIG$sig during step '${RL_CUR:-none}'; stopping"
  if [ -n "$RL_CHILD" ]; then
    kill -TERM "$RL_CHILD" 2>/dev/null
    wait "$RL_CHILD" 2>/dev/null
  fi
  [ -n "$RL_CUR" ] && RL_RC[$RL_CUR]=$code
  if [ "$(rl_elapsed)" -ge "$RL_BUDGET_S" ]; then
    RL_OUTCOME=timeout
    RL_REASON="SIG$sig after job budget ${RL_BUDGET_S}s"
  else
    RL_OUTCOME=failed
    RL_REASON="terminated by SIG$sig (unit stop/timeout or shutdown)"
  fi
  rl_finish "$code"
}

rl_on_exit() {
  local rc=$?
  [ "$RL_DONE" = 1 ] && return
  RL_OUTCOME=failed
  RL_REASON="refresh script exited unexpectedly (rc=$rc)"
  rl_finish "$([ "$rc" -eq 0 ] && echo 1 || echo "$rc")"
}

rl_finish() {
  local forced=${1:-}
  [ "$RL_DONE" = 1 ] && exit "${forced:-0}"
  RL_DONE=1
  local s overall=0 failed=0
  for s in "${RL_STEPS[@]}"; do
    local rc=${RL_RC[$s]}
    if [ -n "$rc" ] && [ "$rc" -ne 0 ]; then
      failed=1
      [ "$overall" -eq 0 ] && overall=$rc
    fi
  done
  [ -n "$forced" ] && overall=$forced
  if [ -z "$RL_OUTCOME" ]; then
    if [ "$RL_TIMED_OUT" = 1 ]; then
      RL_OUTCOME=timeout
      RL_REASON="step or job budget exceeded"
      [ "$overall" -eq 0 ] && overall=124
    elif [ "$failed" = 1 ]; then
      RL_OUTCOME=failed
    else
      RL_OUTCOME=ok
    fi
  fi
  local args=(--job "$RL_JOB" --outcome "$RL_OUTCOME" --overall-exit "$overall"
              --started-at "$RL_STARTED_AT" --log "$LOG"
              --status-dir "$RL_STATUS_DIR")
  [ -n "$RL_REASON" ] && args+=(--reason "$RL_REASON")
  [ "${AE_NO_FRESHNESS:-0}" = 1 ] && args+=(--no-freshness)
  for s in "${RL_STEPS[@]}"; do args+=(--step "$s=${RL_RC[$s]}"); done
  timeout 180 "$AE_PY" -m alpha_engine.refresh_contract "${args[@]}" >>"$LOG" 2>&1
  local crc=$?
  if [ "$crc" -ne 0 ]; then
    rl_log "ERROR: could not write the refresh contract (rc=$crc)"
    [ "$overall" -eq 0 ] && overall=70
  else
    rl_log "contract: $RL_STATUS_DIR (job=$RL_JOB outcome=$RL_OUTCOME)"
  fi
  rl_log "=== $RL_JOB refresh finished $(date '+%Y-%m-%d %H:%M:%S') outcome=$RL_OUTCOME overall_exit=$overall elapsed=$(rl_elapsed)s ==="
  echo "full log: $LOG"
  exit "$overall"
}

# LSE key: LSE_API_KEY env wins; else $LSE_API_KEY_FILE, else
# ../data_keys.txt next to the checkout
# (outside the repo, never committed). Passed only via the environment.
rl_load_lse_key() {
  if [ -z "${LSE_API_KEY:-}" ]; then
    local f
    for f in "${LSE_API_KEY_FILE:-}" "$REPO/../data_keys.txt"; do
      if [ -n "$f" ] && [ -f "$f" ]; then
        LSE_API_KEY="$(grep -o 'lse_live_[^[:space:]]*' "$f" | head -n 1)"
        [ -n "$LSE_API_KEY" ] && break
      fi
    done
    export LSE_API_KEY
  fi
  [ -n "${LSE_API_KEY:-}" ]
}
