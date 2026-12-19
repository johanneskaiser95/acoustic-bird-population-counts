#!/usr/bin/env bash
# Scheduler und Dashboard laufen als eigene systemd-User-Dienste, damit sie einen Absturz von VS Code/Claude überleben.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY=/usr/bin/python3
LOG="$HERE/state/scheduler.log"
mkdir -p "$HERE/state"

queue() { "$PY" "$HERE/source/taskqueue.py" "$@"; }

backends() { # $1 leer = starten, --stop = stoppen
  queue backends | while IFS=$'\t' read -r _name root start; do
    (cd "$root" && env -u PORT -u HOST "./$start" ${1:-}) || echo "Dienst aus $root nicht gestartet"
  done
}

case "${1:-}" in
  start)
    QUIET=0; [[ "${2:-}" == "--quiet" ]] && QUIET=1
    [[ "${2:-}" == "--foreground" ]] && exec "$PY" "$HERE/source/scheduler.py"
    if systemctl --user is-active --quiet compute-scheduler.service; then
      [[ $QUIET == 1 ]] || echo "Scheduler läuft bereits (Log: $LOG)"
      exit 0
    fi
    systemctl --user reset-failed compute-scheduler.service 2>/dev/null || true
    systemd-run --user --unit=compute-scheduler --collect --quiet --working-directory="$HERE" \
      -p "StandardOutput=append:$LOG" -p "StandardError=append:$LOG" "$PY" "$HERE/source/scheduler.py"
    [[ $QUIET == 1 ]] || echo "Scheduler gestartet (Log: $LOG)"
    ;;
  stop)
    # Laufende Tasks leben in eigenen Scopes und laufen weiter; der nächste Start übernimmt sie.
    systemctl --user stop compute-scheduler.service 2>/dev/null || true
    echo "Scheduler gestoppt, laufende Tasks laufen weiter"
    ;;
  status)
    echo "Scheduler: $(systemctl --user is-active compute-scheduler.service 2>/dev/null || true)"
    echo "Dashboard: $(systemctl --user is-active compute-dashboard.service 2>/dev/null || true) $(queue dashboard-url)"
    queue queue "${@:2}"
    ;;
  dashboard)
    if [[ "${2:-}" == "--stop" ]]; then
      systemctl --user stop compute-dashboard.service 2>/dev/null || true
      backends --stop
      exit 0
    fi
    backends
    if ! systemctl --user is-active --quiet compute-dashboard.service; then
      systemctl --user reset-failed compute-dashboard.service 2>/dev/null || true
      systemd-run --user --unit=compute-dashboard --collect --quiet --working-directory="$HERE" \
        "$PY" "$HERE/dashboard/server.py"
    fi
    echo "Dashboard: $(queue dashboard-url)"
    ;;
  submit|release|show|wait|cancel|types)
    queue "$@"
    ;;
  *)
    echo "start [--quiet|--foreground] | stop | status [--repo R] | dashboard [--stop]"
    echo "submit <typ> --repo R … | release --repo R (IDs | --wp WP) | show | wait | cancel | types"
    ;;
esac
