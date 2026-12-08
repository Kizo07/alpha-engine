#!/usr/bin/env bash
# Prune dated price-store backups, keeping the newest N (F12).
#
#   scripts/prune_backups.sh [--dry-run|--apply] [--keep N] [--data-dir DIR]
#
# Candidates (both are full copies of data/prices, ranked together by date):
#   legacy  DATA/prices_yfinance_backup_YYYYMMDD   (old per-build-day copies)
#   new     DATA/backups/prices/YYYYMMDD           (opt-in, see config
#                                                   ingest.backup_yfinance_store)
# Default is --dry-run with --keep 3: prints what would go and the space it
# would free. The OLDEST legacy copy is also kept by default: it is the only
# real pre-LSE-migration yfinance store (later "yfinance" copies are of the
# LSE-built store); pass --no-keep-first to let it go too. --apply deletes,
# and refuses while a refresh holds the lock.
# Nothing else under DATA is touched (catalog.db.bak-*, *.parquet.bak-* are
# left for the owner).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
MODE=dry-run KEEP=3 KEEP_FIRST=1 DATA="${ALPHA_ENGINE_DATA_DIR:-$REPO/data}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry-run; shift ;;
    --apply) MODE=apply; shift ;;
    --keep) KEEP=$2; shift 2 ;;
    --no-keep-first) KEEP_FIRST=0; shift ;;
    --data-dir) DATA=$2; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$DATA" in /*) ;; *) DATA="$REPO/$DATA" ;; esac
[[ "$KEEP" =~ ^[0-9]+$ ]] || { echo "--keep must be a non-negative integer" >&2; exit 2; }
[ -d "$DATA" ] || { echo "no data dir: $DATA" >&2; exit 1; }

# "<YYYYMMDD> <path>" for every candidate, newest first
list() {
  local d base
  for d in "$DATA"/prices_yfinance_backup_[0-9]* "$DATA"/backups/prices/[0-9]*; do
    [ -d "$d" ] || continue
    base="$(basename "$d")"
    base="${base#prices_yfinance_backup_}"
    [[ "$base" =~ ^[0-9]{8}$ ]] || continue
    echo "$base $d"
  done | sort -r
}

mapfile -t ALL < <(list)
FIRST=""
if [ "$KEEP_FIRST" = 1 ]; then
  FIRST="$(list | grep '/prices_yfinance_backup_' | tail -n 1 | cut -d' ' -f2- || true)"
fi
echo "data dir: $DATA"
echo "backups:  ${#ALL[@]} found, keeping newest $KEEP (mode: $MODE)"
if [ "${#ALL[@]}" -le "$KEEP" ]; then
  echo "nothing to prune"
  exit 0
fi

if [ "$MODE" = apply ]; then
  exec 9>"${AE_LOCK_FILE:-/tmp/alpha_engine_refresh.lock}"
  flock -n 9 || { echo "a refresh is running (lock held); try later" >&2; exit 75; }
fi

total=0
i=0
for entry in "${ALL[@]}"; do
  path="${entry#* }"
  i=$((i + 1))
  if [ "$i" -le "$KEEP" ]; then
    echo "  keep   $path"
    continue
  fi
  if [ -n "$FIRST" ] && [ "$path" = "$FIRST" ]; then
    echo "  keep   $path (oldest legacy copy: pre-LSE yfinance store)"
    continue
  fi
  kb=$(du -sk "$path" | cut -f1)
  total=$((total + kb))
  if [ "$MODE" = apply ]; then
    rm -rf -- "$path"
    echo "  DELETED $path ($((kb / 1024)) MB)"
  else
    echo "  would delete $path ($((kb / 1024)) MB)"
  fi
done
verb=$([ "$MODE" = apply ] && echo "freed" || echo "would free")
echo "$verb ~$((total / 1024)) MB"
