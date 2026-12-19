#!/usr/bin/env bash
# Startet Dashboard und Scheduler-Oberfläche und öffnet sie im Browser. --stop beendet das Dashboard.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
"$HERE/scheduler.sh" dashboard "$@"
if [[ "${1:-}" != "--stop" ]] && command -v xdg-open >/dev/null; then
  xdg-open "http://127.0.0.1:8090/" >/dev/null 2>&1 &
fi
