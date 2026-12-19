#!/bin/sh
# Erzwungener Befehl für den Schlüssel des Uni-Workers (authorized_keys): lesen nur in outbox, schreiben nur in inbox.
B=/home/johannes/projects/bird_population/compute_tasks/pull/uni
case "$SSH_ORIGINAL_COMMAND" in
  "rsync --server --sender "*) exec /usr/bin/rrsync -ro "$B/outbox" ;;
  "rsync --server "*) exec /usr/bin/rrsync -wo "$B/inbox" ;;
  *) echo "nicht erlaubt" >&2; exit 1 ;;
esac
