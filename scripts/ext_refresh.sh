#!/usr/bin/env bash
# alpha_engine weekly alt-data refresh (slow universe-keyed sources).
# Split out of the daily job because edgar/form4/finra/pageviews walk the
# full S&P500 universe (thousands of guarded HTTP calls). Scheduled by
# alpha-engine-ext-weekly.timer, Saturday 06:00 local; no LLM involved.
#
# One step per source (per-step exit codes in the contract; a hung source
# cannot starve the others), then build --skip-ingest so new alt-data is
# queryable. LSE sources are excluded: the daily job owns them.
# Budgets: job 6 h (unit TimeoutStartSec backstop above it), 1 h per
# source, build 40 min, lock wait 1 h.
# Contract: data/reports/status/latest_ext_weekly.json on every outcome.
set -u
# shellcheck source=scripts/_refresh_lib.sh
. "$(dirname "${BASH_SOURCE[0]:-$0}")/_refresh_lib.sh"

rl_init ext_weekly "${AE_EXT_BUDGET_S:-21600}"
mapfile -t SOURCES < <("$AE" ext list 2>>"$LOG" | grep -v '^lse_' | grep .)
if [ "${#SOURCES[@]}" -eq 0 ]; then
  RL_OUTCOME=failed
  RL_REASON="could not list ext sources (alpha-engine ext list)"
  rl_finish 1
fi
rl_plan "${SOURCES[@]}" build
rl_lock "${AE_EXT_LOCK_WAIT_S:-3600}"

for src in "${SOURCES[@]}"; do
  rl_step "$src" 3600 "$AE" ext refresh --source "$src" --no-sync-views
done
rl_step build 2400 "$AE" build --skip-ingest

rl_finish
