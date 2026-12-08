#!/usr/bin/env bash
# Manual LSE-only refresh (London Strategic Edge vendor legs + build).
# The scheduled path is daily_refresh.sh, which already runs these legs
# first; this wrapper exists for ad-hoc catch-up runs. It shares the
# refresh lock and writes data/reports/status/latest_lse.json (it does NOT
# overwrite the canonical latest_refresh.json).
exec "$(dirname "${BASH_SOURCE[0]:-$0}")/daily_refresh.sh" --job lse --no-factors "$@"
