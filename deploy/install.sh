#!/usr/bin/env bash
# Install / update the alpha_engine user timers and the shared MCP daemon
# (alpha-engined.service) from THIS checkout.
# Idempotent: re-running with no changes is a no-op apart from
# daemon-reload. See docs/OPERATIONS.md ("Install / cut over").
#
#   deploy/install.sh [--repo PATH] [--dry-run]
#
# - renders deploy/systemd/*.{service,timer} with @REPO@ -> repo path into
#   ~/.config/systemd/user/ (only files whose content changed are written)
# - retires the obsolete alpha-engine-lse.{service,timer} (disables the
#   timer; moves the unit files to ~/.config/systemd/user/alpha-engine-retired/)
# - systemctl --user daemon-reload; enables + starts the timers (a timer
#   start does NOT start the service; Persistent=true may catch up a
#   missed run right away)
# - enables + starts alpha-engined.service (restarted when its unit file
#   changed; shims reconnect transparently). --no-daemon skips it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
DRY=0
DAEMON=1
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$(cd "$2" && pwd)"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --no-daemon) DAEMON=0; shift ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SRC="$REPO/deploy/systemd"
TIMERS=(alpha-engine-daily.timer alpha-engine-ext-weekly.timer)
DAEMON_UNIT=alpha-engined.service
daemon_changed=0
daemon_was_active=0
systemctl --user is-active --quiet "$DAEMON_UNIT" 2>/dev/null && daemon_was_active=1
OBSOLETE=(alpha-engine-lse.timer alpha-engine-lse.service)

run() {
  if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else echo "+ $*"; "$@"; fi
}

for need in "$REPO/.venv/bin/alpha-engine" "$REPO/.venv/bin/python" \
            "$REPO/scripts/daily_refresh.sh" "$REPO/scripts/ext_refresh.sh" \
            "$REPO/scripts/_refresh_lib.sh"; do
  [ -e "$need" ] || { echo "missing $need (is --repo the final checkout?)" >&2; exit 1; }
done
"$REPO/.venv/bin/python" -c "import alpha_engine.refresh_contract, alpha_engine.daemon" \
  || { echo "alpha_engine (refresh_contract, daemon) not importable from $REPO/.venv" >&2; exit 1; }

echo "repo:     $REPO"
echo "unit dir: $UNIT_DIR"
run mkdir -p "$UNIT_DIR"

changed=0
for f in "$SRC"/*.service "$SRC"/*.timer; do
  name="$(basename "$f")"
  if [ "$name" = "$DAEMON_UNIT" ] && [ "$DAEMON" = 0 ]; then
    echo "  skipped $name (--no-daemon)"
    continue
  fi
  rendered="$(sed "s|@REPO@|$REPO|g" "$f")"
  if [ -f "$UNIT_DIR/$name" ] && [ "$(cat "$UNIT_DIR/$name")" = "$rendered" ]; then
    echo "  unchanged $name"
    continue
  fi
  changed=1
  [ "$name" = "$DAEMON_UNIT" ] && daemon_changed=1
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] write $UNIT_DIR/$name"
  else
    tmp="$(mktemp "$UNIT_DIR/.$name.XXXXXX")"
    printf '%s\n' "$rendered" > "$tmp"
    chmod 644 "$tmp"
    mv -f "$tmp" "$UNIT_DIR/$name"
    echo "  wrote $name"
  fi
done

# retire the racing 18:00 LSE timer (now the first leg of the daily job)
if systemctl --user is-active --quiet alpha-engine-lse.service 2>/dev/null; then
  echo "NOTE: alpha-engine-lse.service is running now; it is left alone and"
  echo "      will finish on its own (only its timer is disabled)."
fi
for u in "${OBSOLETE[@]}"; do
  if [ -f "$UNIT_DIR/$u" ]; then
    if [[ "$u" == *.timer ]]; then
      run systemctl --user disable --now "$u" || true
    fi
    run mkdir -p "$UNIT_DIR/alpha-engine-retired"
    run mv -f "$UNIT_DIR/$u" "$UNIT_DIR/alpha-engine-retired/$u"
    changed=1
  fi
done

run systemctl --user daemon-reload
for t in "${TIMERS[@]}"; do
  run systemctl --user enable --now "$t"
done
if [ "$DAEMON" = 1 ]; then
  run systemctl --user enable --now "$DAEMON_UNIT"
  if [ "$daemon_changed" = 1 ] && [ "$daemon_was_active" = 1 ]; then
    # stateless daemon: shims reconnect and retry idempotent calls
    run systemctl --user restart "$DAEMON_UNIT"
  fi
fi
[ "$changed" = 0 ] && echo "units already up to date"
if [ "$DRY" = 0 ]; then
  systemctl --user list-timers --all --no-pager | grep -E 'NEXT|alpha-engine' || true
  if [ "$DAEMON" = 1 ]; then
    "$REPO/.venv/bin/python" -m alpha_engine.daemon status >/dev/null 2>&1 \
      && echo "alpha-engined: healthy ($("$REPO/.venv/bin/python" -m alpha_engine.daemon endpoint))" \
      || echo "alpha-engined: not answering yet (systemctl --user status $DAEMON_UNIT)"
  fi
  if ! loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q yes; then
    echo "note: lingering is off -> timers only fire while $USER has a session"
    echo "      (enable with: loginctl enable-linger $USER)"
  fi
fi
